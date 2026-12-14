// SPDX-License-Identifier: MIT
#include <errno.h>
#include <fcntl.h>
#include <glob.h>
#include <math.h>
#include <poll.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <linux/videodev2.h>

static int fails;
#define CHECK(c) do { \
	if (!(c)) { \
		fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #c); \
		fails++; \
	} \
} while (0)

enum mock_dev_kind {
	DEV_NONE = 0,
	DEV_MCTF,
	DEV_SCALER,
	DEV_EXPBUF,
};

#define MOCK_FD_BASE 1000
#define MOCK_MAX_FDS 64
#define MOCK_MAX_MAPS 32

struct mock_fd {
	bool used;
	enum mock_dev_kind kind;
	uint32_t out_size, cap_size;
};

struct mock_map {
	void *ptr;
	size_t len;
};

static struct mock_fd mock_fds[MOCK_MAX_FDS];
static struct mock_map mock_maps[MOCK_MAX_MAPS];
static int live_dev_fds;
static int live_expbuf_fds;
static int live_maps;

static bool fail_out_cap_reqbufs;
static bool bad_nv12_fmt;
static bool bad_querybuf_len;

static int dqbuf_mode; /* 0: EAGAIN forever, 1: EINTR once then ok, 2: OOB index */
static int poll_calls;
static int poll_eintr_left;
static uint32_t dqbuf_calls;

static void mock_reset(void)
{
	memset(mock_fds, 0, sizeof(mock_fds));
	memset(mock_maps, 0, sizeof(mock_maps));
	live_dev_fds = 0;
	live_expbuf_fds = 0;
	live_maps = 0;
	fail_out_cap_reqbufs = false;
	bad_nv12_fmt = false;
	bad_querybuf_len = false;
	dqbuf_mode = 0;
	poll_calls = 0;
	poll_eintr_left = 0;
	dqbuf_calls = 0;
}

static int alloc_mock_fd(enum mock_dev_kind kind)
{
	for (int i = 0; i < MOCK_MAX_FDS; i++) {
		if (!mock_fds[i].used) {
			mock_fds[i].used = true;
			mock_fds[i].kind = kind;
			mock_fds[i].out_size = 0;
			mock_fds[i].cap_size = 0;
			if (kind == DEV_EXPBUF)
				live_expbuf_fds++;
			else
				live_dev_fds++;
			return MOCK_FD_BASE + i;
		}
	}
	errno = EMFILE;
	return -1;
}

static struct mock_fd *get_mock_fd(int fd)
{
	int idx = fd - MOCK_FD_BASE;

	if (idx < 0 || idx >= MOCK_MAX_FDS || !mock_fds[idx].used)
		return NULL;
	return &mock_fds[idx];
}

static int mock_glob(const char *pattern, int flags,
		     int (*errfunc)(const char *, int), glob_t *pglob)
{
	static char *paths[2];
	static char p0[] = "/dev/video0";
	static char p1[] = "/dev/video1";

	(void)pattern;
	(void)flags;
	(void)errfunc;
	paths[0] = p0;
	paths[1] = p1;
	pglob->gl_pathc = 2;
	pglob->gl_pathv = paths;
	return 0;
}

static void mock_globfree(glob_t *pglob)
{
	(void)pglob;
}

static int mock_open(const char *path, int flags, ...)
{
	(void)flags;
	if (!strcmp(path, "/dev/video0"))
		return alloc_mock_fd(DEV_MCTF);
	if (!strcmp(path, "/dev/video1"))
		return alloc_mock_fd(DEV_SCALER);
	errno = ENOENT;
	return -1;
}

static int mock_close(int fd)
{
	struct mock_fd *m = get_mock_fd(fd);

	if (!m) {
		errno = EBADF;
		return -1;
	}
	if (m->kind == DEV_EXPBUF)
		live_expbuf_fds--;
	else
		live_dev_fds--;
	m->used = false;
	return 0;
}

static void *mock_mmap(void *addr, size_t len, int prot, int flags, int fd, off_t off)
{
	void *p;

	(void)addr;
	(void)prot;
	(void)flags;
	(void)fd;
	(void)off;
	p = calloc(1, len ? len : 1);
	if (!p) {
		errno = ENOMEM;
		return MAP_FAILED;
	}
	for (int i = 0; i < MOCK_MAX_MAPS; i++) {
		if (!mock_maps[i].ptr) {
			mock_maps[i].ptr = p;
			mock_maps[i].len = len;
			live_maps++;
			return p;
		}
	}
	free(p);
	errno = ENOMEM;
	return MAP_FAILED;
}

static int mock_munmap(void *addr, size_t len)
{
	for (int i = 0; i < MOCK_MAX_MAPS; i++) {
		if (mock_maps[i].ptr == addr && mock_maps[i].len == len) {
			free(addr);
			mock_maps[i].ptr = NULL;
			mock_maps[i].len = 0;
			live_maps--;
			return 0;
		}
	}
	errno = EINVAL;
	return -1;
}

static int mock_poll(struct pollfd *fds, nfds_t nfds, int timeout)
{
	(void)nfds;
	(void)timeout;
	poll_calls++;
	if (poll_calls > 50) {
		/* Guard against an infinite busy-spin in dqbuf(). */
		fds[0].revents = 0;
		return 0;
	}
	if (dqbuf_mode == 0) {
		/* Output queue is ready, capture queue is stalled. */
		if (fds[0].events & POLLOUT) {
			fds[0].revents = POLLOUT;
			return 1;
		}
		fds[0].revents = 0;
		return 0;
	}
	if (dqbuf_mode == 1) {
		if (poll_eintr_left > 0) {
			poll_eintr_left--;
			errno = EINTR;
			return -1;
		}
		fds[0].revents = fds[0].events & POLLIN ? POLLIN : POLLOUT;
		return 1;
	}
	fds[0].revents = POLLIN;
	return 1;
}

static int mock_ioctl(int fd, unsigned long req, void *arg)
{
	struct mock_fd *m = get_mock_fd(fd);

	if (!m) {
		errno = EBADF;
		return -1;
	}
	if (req == VIDIOC_QUERYCAP) {
		struct v4l2_capability *cap = arg;

		cap->device_caps = V4L2_CAP_VIDEO_M2M_MPLANE;
		snprintf((char *)cap->card, sizeof(cap->card), "%s",
			 m->kind == DEV_MCTF ? "Apple AVE MCTF" : "Apple Scaler");
		return 0;
	}
	if (req == VIDIOC_ENUM_FMT) {
		struct v4l2_fmtdesc *d = arg;
		static const uint32_t fmts[] = {
			V4L2_PIX_FMT_NV12,
			v4l2_fourcc('A', 'L', '8', 'V'),
		};

		if (d->index >= 2) {
			errno = EINVAL;
			return -1;
		}
		d->pixelformat = fmts[d->index];
		return 0;
	}
	if (req == VIDIOC_S_FMT) {
		struct v4l2_format *f = arg;
		uint32_t w = f->fmt.pix_mp.width;
		uint32_t h = f->fmt.pix_mp.height;
		uint32_t bpl = bad_nv12_fmt && f->fmt.pix_mp.pixelformat == V4L2_PIX_FMT_NV12 ?
			w / 2 : w;
		uint32_t sz = bpl * (h + h / 2);

		f->fmt.pix_mp.plane_fmt[0].bytesperline = bpl;
		f->fmt.pix_mp.plane_fmt[0].sizeimage = sz;
		if (f->type == V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE)
			m->out_size = sz;
		else
			m->cap_size = sz;
		return 0;
	}
	if (req == VIDIOC_REQBUFS) {
		struct v4l2_requestbuffers *rb = arg;

		if (fail_out_cap_reqbufs && m->kind == DEV_SCALER &&
		    rb->type == V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE &&
		    rb->memory == V4L2_MEMORY_MMAP && live_expbuf_fds >= 4) {
			errno = ENOMEM;
			return -1;
		}
		return 0;
	}
	if (req == VIDIOC_QUERYBUF) {
		struct v4l2_buffer *b = arg;
		uint32_t sz = b->type == V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE ?
			m->out_size : m->cap_size;

		b->m.planes[0].length = bad_querybuf_len ? sz / 2 : sz;
		b->m.planes[0].m.mem_offset = b->index * 4096u;
		return 0;
	}
	if (req == VIDIOC_EXPBUF) {
		struct v4l2_exportbuffer *e = arg;
		int efd = alloc_mock_fd(DEV_EXPBUF);

		if (efd < 0)
			return -1;
		e->fd = efd;
		return 0;
	}
	if (req == VIDIOC_STREAMON || req == VIDIOC_STREAMOFF)
		return 0;
	if (req == VIDIOC_DQBUF) {
		struct v4l2_buffer *b = arg;

		dqbuf_calls++;
		if (dqbuf_mode == 0) {
			errno = EAGAIN;
			return -1;
		}
		if (dqbuf_mode == 1) {
			if (dqbuf_calls == 1) {
				errno = EAGAIN;
				return -1;
			}
			b->index = 0;
			b->flags = 0;
			return 0;
		}
		if (dqbuf_mode == 2) {
			b->index = 2; /* NBUF == 2 -> out of bounds */
			b->flags = 0;
			return 0;
		}
	}
	errno = ENOTTY;
	return -1;
}

#define open mock_open
#define close mock_close
#define ioctl mock_ioctl
#define mmap mock_mmap
#define munmap mock_munmap
#define glob mock_glob
#define globfree mock_globfree
#define poll mock_poll

#include "../src/ave/backend_ave.c"

#undef open
#undef close
#undef ioctl
#undef mmap
#undef munmap
#undef glob
#undef globfree
#undef poll

static void test_dqbuf_poll_and_bounds(void)
{
	struct node n;
	uint32_t idx = 99;

	/* Stalled CAPTURE queue with OUTPUT queue ready must not busy-spin. */
	mock_reset();
	init_node(&n);
	n.fd = alloc_mock_fd(DEV_MCTF);
	n.cap_mem = V4L2_MEMORY_MMAP;
	dqbuf_mode = 0;
	CHECK(dqbuf(&n, CAPQ, &idx) == -ETIMEDOUT);
	CHECK(poll_calls == 1);
	mock_close(n.fd);

	/* EINTR during poll must retry rather than failing with -ETIMEDOUT. */
	mock_reset();
	init_node(&n);
	n.fd = alloc_mock_fd(DEV_MCTF);
	n.cap_mem = V4L2_MEMORY_MMAP;
	dqbuf_mode = 1;
	poll_eintr_left = 1;
	CHECK(dqbuf(&n, CAPQ, &idx) == 0);
	CHECK(idx == 0);
	CHECK(poll_calls == 2);
	mock_close(n.fd);

	/* Out-of-range buffer index from driver must be rejected. */
	mock_reset();
	init_node(&n);
	n.fd = alloc_mock_fd(DEV_MCTF);
	n.cap_mem = V4L2_MEMORY_MMAP;
	dqbuf_mode = 2;
	CHECK(dqbuf(&n, CAPQ, &idx) == -EIO);
	mock_close(n.fd);
}

static void test_get_nv12_strength_clamp(void)
{
	uint8_t src[8 * 6];
	uint8_t in_y[8 * 4], in_uv[8 * 2];
	uint8_t out_y[8 * 4], out_uv[8 * 2];
	struct cdn_frame in = { in_y, in_uv, 8, 4, 8, 8 };
	struct cdn_frame out = { out_y, out_uv, 8, 4, 8, 8 };

	memset(src, 200, sizeof(src));
	memset(in_y, 40, sizeof(in_y));
	memset(in_uv, 128, sizeof(in_uv));

	/* NaN and negative strength must clamp to 0 (pass input through) without UB. */
	get_nv12(&out, src, 8, 4, &in, NAN);
	CHECK(out_y[0] == 40 && out_uv[0] == 128);
	get_nv12(&out, src, 8, 4, &in, -1.0f);
	CHECK(out_y[0] == 40 && out_uv[0] == 128);

	/* +Inf strength must clamp to 1 (copy filtered buffer) without UB. */
	get_nv12(&out, src, 8, 4, &in, INFINITY);
	CHECK(out_y[0] == 200 && out_uv[0] == 200);
}

static void test_create_fallback_no_leak_and_validation(void)
{
	void *st;

	/* Invalid dimensions are rejected before touching devices. */
	mock_reset();
	CHECK(!ave_create(0, 16, 0));
	CHECK(!ave_create(-16, 16, 0));
	CHECK(!ave_create(17, 16, 0));
	CHECK(!ave_create(CDN_MAX_FRAME_DIM + 2, 16, 0));
	CHECK(live_dev_fds == 0 && live_maps == 0 && live_expbuf_fds == 0);

	/* Partial setup_chain() failure after mctf exports dmabufs must not leak. */
	mock_reset();
	unsetenv("CDN_AVE_NO_SCALER");
	fail_out_cap_reqbufs = true;
	st = ave_create(16, 16, 0);
	CHECK(st != NULL);
	CHECK(live_expbuf_fds == 0);
	ave_destroy(st);
	CHECK(live_dev_fds == 0 && live_maps == 0 && live_expbuf_fds == 0);

	/* Undersized NV12 stride/sizeimage or QUERYBUF length must be rejected. */
	mock_reset();
	setenv("CDN_AVE_NO_SCALER", "1", 1);
	bad_nv12_fmt = true;
	CHECK(!ave_create(16, 16, 0));
	CHECK(live_dev_fds == 0 && live_maps == 0);

	mock_reset();
	bad_querybuf_len = true;
	CHECK(!ave_create(16, 16, 0));
	CHECK(live_dev_fds == 0 && live_maps == 0);
	unsetenv("CDN_AVE_NO_SCALER");
}

int main(void)
{
	test_dqbuf_poll_and_bounds();
	test_get_nv12_strength_clamp();
	test_create_fallback_no_leak_and_validation();
	printf(fails ? "FAIL\n" : "PASS\n");
	return fails != 0;
}

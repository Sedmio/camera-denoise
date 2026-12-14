// SPDX-License-Identifier: MIT
#include <errno.h>
#include <fcntl.h>
#include <glob.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static int fails;
#define CHECK(c) do { \
	if (!(c)) { \
		fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #c); \
		fails++; \
	} \
} while (0)

static int mock_ioctl(int fd, unsigned long req, void *arg)
{
	(void)fd;
	(void)req;
	(void)arg;
	return 0;
}

#define ioctl mock_ioctl
#include "../src/ane/backend_ane.c"
#undef ioctl

int main(void)
{
	/* 6x4 frame -> gw = 3 (< 8), so scalar tail runs even on aarch64 NEON. */
	const int w = 6, h = 4;
	struct ane a;
	uint8_t in_y[6 * 4], in_uv[6 * 2];
	uint8_t out_y[6 * 4], out_uv[6 * 2];
	struct cdn_frame in = { in_y, in_uv, w, h, w, w };
	struct cdn_frame out = { out_y, out_uv, w, h, w, w };
	struct cdn_frame bad_out = { out_y, out_uv, w - 2, h, w, w };

	/* Oversized frame dimensions must be rejected cleanly. */
	CHECK(!ane_create(CDN_MAX_FRAME_DIM + 2, 16, 0));

	memset(&a, 0, sizeof(a));
	a.fd = -1;
	a.gw = w / 2;
	a.gh = h / 2;
	a.row = ((size_t)a.gw * 2 + 63) & ~(size_t)63;
	a.in_size = IN_PLANES * a.row * (size_t)a.gh;
	a.out_size = OUT_PLANES * a.row * (size_t)a.gh;
	a.in = calloc(1, a.in_size);
	a.out = calloc(1, a.out_size);
	CHECK(a.in && a.out);
	for (int i = 0; i < 256; i++)
		a.lut[i] = (_Float16)(i / 255.0f);

	memset(in_y, 100, sizeof(in_y));
	memset(in_uv, 128, sizeof(in_uv));

	/* Output geometry mismatch must be rejected. */
	CHECK(ane_process(&a, &in, &bad_out, NULL, 1.0f) == -EINVAL);

	/* NaN strength must clamp to 0 without float-cast-overflow UB. */
	memset(a.out, 0, a.out_size);
	memset(out_y, 0, sizeof(out_y));
	CHECK(ane_process(&a, &in, &out, NULL, NAN) == 0);
	CHECK(out_y[0] == 100 && out_y[1] == 100);

	/* FP16 NaN and +Inf residuals from the ANE surface must clamp without UB. */
	{
		_Float16 *r0 = plane(a.out, a.row, a.gh, 0);
		_Float16 *r1 = plane(a.out, a.row, a.gh, 1);

		r0[0] = (_Float16)(NAN);
		r1[0] = (_Float16)(INFINITY);
		r0[1] = (_Float16)(-INFINITY);
	}
	CHECK(ane_process(&a, &in, &out, NULL, 1.0f) == 0);
	CHECK(out_y[0] == 0);
	CHECK(out_y[1] == 255);
	CHECK(out_y[2] == 0);

	free(a.in);
	free(a.out);
	printf(fails ? "FAIL\n" : "PASS\n");
	return fails != 0;
}

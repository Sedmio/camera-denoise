// SPDX-License-Identifier: MIT
/* CPU backend: NEON and scalar agree bit for bit, and noise goes down. */
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/backend.h"
#include "../src/cpu/denoise_cpu.h"

#define W 320
#define H 180

static uint32_t rng = 12345;
static double gauss(void)
{
	double u, v;
	rng = rng * 1103515245u + 12345u; u = ((rng >> 8) + 1) / 16777217.0;
	rng = rng * 1103515245u + 12345u; v = ((rng >> 8) + 1) / 16777217.0;
	return sqrt(-2 * log(u)) * cos(6.283185307 * v);
}

/* clean scene: gradients, a few edges, and a block moving right */
static void truth(uint8_t *f, int t)
{
	for (int y = 0; y < H; y++)
		for (int x = 0; x < W; x++) {
			int v = 40 + x / 4 + ((y / 30) & 1) * 30;
			if (x >= 40 + 3 * t && x < 90 + 3 * t && y >= 60 && y < 120)
				v = 25;
			f[y * W + x] = (uint8_t)v;
		}
	for (int i = 0; i < W * H / 2; i++)
		f[W * H + i] = (uint8_t)(128 + ((i & 1) ? 10 : -6));
}

static void noisy(uint8_t *dst, const uint8_t *src, double sigma)
{
	for (int i = 0; i < W * H * 3 / 2; i++) {
		double v = src[i] + gauss() * (i < W * H ? sigma : sigma / 2);
		dst[i] = (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v + 0.5);
	}
}

static double mse_y(const uint8_t *a, const uint8_t *b, int x0, int x1, int y0, int y1)
{
	double e = 0;
	for (int y = y0; y < y1; y++)
		for (int x = x0; x < x1; x++) {
			double d = (double)a[y * W + x] - b[y * W + x];
			e += d * d;
		}
	return e / ((x1 - x0) * (y1 - y0));
}

int main(void)
{
	size_t fs = W * H * 3 / 2;
	uint8_t *t = malloc(fs), *n = malloc(fs), *o1 = malloc(fs), *o2 = malloc(fs);
	void *sa = cdn_cpu_create(W, H, 1), *sb = cdn_cpu_create(W, H, 3);
	int fails = 0;
	double raw_mse = 0, den_mse = 0, ghost_raw = 0, ghost_den = 0;

	for (int i = 0; i < 40; i++) {
		struct cdn_frame fi = { n, n + W * H, W, H, W, W };
		struct cdn_frame fa = { o1, o1 + W * H, W, H, W, W };
		struct cdn_frame fb = { o2, o2 + W * H, W, H, W, W };
		truth(t, i);
		noisy(n, t, 8.0);
		cdn_cpu_process_ex(sa, &fi, &fa, 1.0f, false);
		cdn_cpu_process_ex(sb, &fi, &fb, 1.0f, true);
		if (memcmp(o1, o2, fs)) {
			size_t k = 0;
			while (o1[k] == o2[k]) k++;
			fprintf(stderr, "frame %d: scalar and NEON differ at byte %zu (%u vs %u)\n",
				i, k, o1[k], o2[k]);
			fails++;
			break;
		}
		if (i >= 15) {
			/* static region (top), and the band the block just left */
			raw_mse += mse_y(n, t, 0, W, 0, 50);
			den_mse += mse_y(o1, t, 0, W, 0, 50);
			int bx = 40 + 3 * i;
			ghost_raw += mse_y(n, t, bx - 12, bx, 60, 120);
			ghost_den += mse_y(o1, t, bx - 12, bx, 60, 120);
		}
	}
	double gain_db = 10 * log10(raw_mse / den_mse);
	printf("static region: %.2f dB better; trail behind the block: raw mse %.1f, denoised %.1f\n",
	       gain_db, ghost_raw / 25, ghost_den / 25);
	if (gain_db < 8) {
		fprintf(stderr, "static noise reduction %.2f dB < 8 dB\n", gain_db);
		fails++;
	}
	/* the trail must not be worse than leaving the noise in */
	if (ghost_den > ghost_raw) {
		fprintf(stderr, "ghosting: trail mse %.1f > raw %.1f\n", ghost_den / 25, ghost_raw / 25);
		fails++;
	}
	/* Non-finite strength must clamp cleanly to 0 (pass-through) without UB. */
	{
		struct cdn_frame fi = { n, n + W * H, W, H, W, W };
		struct cdn_frame fa = { o1, o1 + W * H, W, H, W, W };
		struct cdn_frame fb = { o2, o2 + W * H, W, H, W, W };
		cdn_cpu_process_ex(sa, &fi, &fa, NAN, false);
		cdn_cpu_process_ex(sb, &fi, &fb, NAN, true);
		if (memcmp(o1, n, fs) || memcmp(o2, n, fs)) {
			fprintf(stderr, "NaN strength did not clamp to pass-through\n");
			fails++;
		}
		cdn_cpu_process_ex(sa, &fi, &fa, INFINITY, false);
		cdn_cpu_process_ex(sb, &fi, &fb, INFINITY, true);
		if (memcmp(o1, o2, fs)) {
			fprintf(stderr, "+Inf strength scalar/NEON mismatch\n");
			fails++;
		}
	}
	/* Reject NULL arguments, short/negative strides, and huge overflowing dimensions. */
	{
		struct cdn_frame valid = { n, n + W * H, W, H, W, W };
		struct cdn_frame out_ok = { o1, o1 + W * H, W, H, W, W };
		struct cdn_frame bad;

		if (cdn_cpu_process_ex(NULL, &valid, &out_ok, 1.0f, false) != -EINVAL ||
		    cdn_cpu_process_ex(sa, NULL, &out_ok, 1.0f, false) != -EINVAL ||
		    cdn_cpu_process_ex(sa, &valid, NULL, 1.0f, false) != -EINVAL) {
			fprintf(stderr, "NULL ctx/frame not rejected with -EINVAL\n");
			fails++;
		}
		bad = valid; bad.y = NULL;
		if (cdn_cpu_process_ex(sa, &bad, &out_ok, 1.0f, false) != -EINVAL) {
			fprintf(stderr, "NULL in->y not rejected\n");
			fails++;
		}
		bad = valid; bad.uv = NULL;
		if (cdn_cpu_process_ex(sa, &bad, &out_ok, 1.0f, false) != -EINVAL) {
			fprintf(stderr, "NULL in->uv not rejected\n");
			fails++;
		}
		bad = out_ok; bad.y = NULL;
		if (cdn_cpu_process_ex(sa, &valid, &bad, 1.0f, false) != -EINVAL) {
			fprintf(stderr, "NULL out->y not rejected\n");
			fails++;
		}
		bad = out_ok; bad.uv = NULL;
		if (cdn_cpu_process_ex(sa, &valid, &bad, 1.0f, false) != -EINVAL) {
			fprintf(stderr, "NULL out->uv not rejected\n");
			fails++;
		}
		bad = valid; bad.stride_y = W - 2;
		if (cdn_cpu_process_ex(sa, &bad, &out_ok, 1.0f, false) != -EINVAL) {
			fprintf(stderr, "short in->stride_y not rejected\n");
			fails++;
		}
		bad = valid; bad.stride_uv = -W;
		if (cdn_cpu_process_ex(sa, &bad, &out_ok, 1.0f, false) != -EINVAL) {
			fprintf(stderr, "negative in->stride_uv not rejected\n");
			fails++;
		}
		bad = out_ok; bad.stride_y = 0;
		if (cdn_cpu_process_ex(sa, &valid, &bad, 1.0f, false) != -EINVAL) {
			fprintf(stderr, "zero out->stride_y not rejected\n");
			fails++;
		}
		bad = out_ok; bad.stride_uv = W - 1;
		if (cdn_cpu_process_ex(sa, &valid, &bad, 1.0f, false) != -EINVAL) {
			fprintf(stderr, "short out->stride_uv not rejected\n");
			fails++;
		}
		cdn_cpu_backend()->reset(NULL);
		if (cdn_cpu_backend()->noise_sigma(NULL) != 0.0f) {
			fprintf(stderr, "noise_sigma(NULL) != 0\n");
			fails++;
		}
		if (cdn_cpu_create(CDN_MAX_FRAME_DIM + 2, 64, 1) != NULL ||
		    cdn_cpu_create(64, CDN_MAX_FRAME_DIM + 2, 1) != NULL ||
		    cdn_cpu_create(INT_MAX & ~1, INT_MAX & ~1, 1) != NULL) {
			fprintf(stderr, "oversized dimensions should be rejected\n");
			fails++;
		}
	}
	cdn_cpu_destroy(sa);
	cdn_cpu_destroy(sb);
	/* Verify the luma gate: same noise sigma=8 on a bright scene (meanY ~ 180)
	 * stays at the baseline 1/8 temporal floor (less aggressive than the dark
	 * scene above) and still matches scalar vs NEON bit for bit. */
	{
		void *ba = cdn_cpu_create(W, H, 1), *bb = cdn_cpu_create(W, H, 2);
		double br_raw = 0, br_den = 0;

		rng = 12345;
		for (int i = 0; i < 40; i++) {
			struct cdn_frame fi = { n, n + W * H, W, H, W, W };
			struct cdn_frame fa = { o1, o1 + W * H, W, H, W, W };
			struct cdn_frame fb = { o2, o2 + W * H, W, H, W, W };
			truth(t, i);
			for (int k = 0; k < W * H; k++) {
				int v = t[k] + 100;
				t[k] = (uint8_t)(v > 235 ? 235 : v);
			}
			noisy(n, t, 8.0);
			cdn_cpu_process_ex(ba, &fi, &fa, 1.0f, false);
			cdn_cpu_process_ex(bb, &fi, &fb, 1.0f, true);
			if (memcmp(o1, o2, fs)) {
				fprintf(stderr, "bright frame %d: scalar and NEON differ\n", i);
				fails++;
				break;
			}
			if (i >= 15) {
				br_raw += mse_y(n, t, 0, W, 0, 50);
				br_den += mse_y(o1, t, 0, W, 0, 50);
			}
		}
		double bright_db = 10 * log10(br_raw / br_den);
		printf("bright static region: %.2f dB better (dark %.2f dB)\n", bright_db, gain_db);
		if (bright_db < 8 || gain_db <= bright_db + 0.5) {
			fprintf(stderr, "luma gate did not deepen dark reduction (dark %.2f vs bright %.2f)\n",
				gain_db, bright_db);
			fails++;
		}
		cdn_cpu_destroy(ba);
		cdn_cpu_destroy(bb);
	}
	free(t); free(n); free(o1); free(o2);
	printf(fails ? "FAIL\n" : "PASS\n");
	return fails != 0;
}

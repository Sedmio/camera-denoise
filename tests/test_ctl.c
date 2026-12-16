/* SPDX-License-Identifier: MIT */
#include "../src/ctl.h"

#include <assert.h>
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#include <spa/param/props.h>
#include <spa/pod/builder.h>

static void test_parse(void)
{
	struct cdn_ctl_req req;
	char err[128];

	assert(cdn_ctl_parse("status", &req, err, sizeof(err)) == 0);
	assert(req.status_only);

	assert(cdn_ctl_parse("framing=on", &req, err, sizeof(err)) == 0);
	assert(!req.status_only && req.framing == CDN_CTL_FRAMING_ON);

	assert(cdn_ctl_parse("framing=off", &req, err, sizeof(err)) == 0);
	assert(req.framing == CDN_CTL_FRAMING_OFF);

	assert(cdn_ctl_parse("framing=toggle", &req, err, sizeof(err)) == 0);
	assert(req.framing == CDN_CTL_FRAMING_TOGGLE);

	assert(cdn_ctl_parse("framing=on,zoom=2.25,background=blur", &req, err, sizeof(err)) == 0);
	assert(req.framing == CDN_CTL_FRAMING_ON);
	assert(req.set_zoom && fabsf(req.zoom - 2.25f) < 1e-6f);
	assert(req.background == CDN_CTL_BG_BLUR);

	assert(cdn_ctl_parse("zoom=auto", &req, err, sizeof(err)) == 0);
	assert(req.set_zoom && req.zoom == 0.0f);

	assert(cdn_ctl_parse("background=replace:/tmp/bg.png", &req, err, sizeof(err)) == 0);
	assert(req.background == CDN_CTL_BG_REPLACE);
	assert(req.set_bg_path && strcmp(req.bg_path, "/tmp/bg.png") == 0);

	/* Invalid inputs */
	assert(cdn_ctl_parse("", &req, err, sizeof(err)) == -EINVAL);
	assert(cdn_ctl_parse("bogus=1", &req, err, sizeof(err)) == -EINVAL);
	assert(cdn_ctl_parse("framing=maybe", &req, err, sizeof(err)) == -EINVAL);
	assert(cdn_ctl_parse("framing=on,framing=off", &req, err, sizeof(err)) == -EINVAL);
	assert(cdn_ctl_parse("framing=on,", &req, err, sizeof(err)) == -EINVAL);
	assert(cdn_ctl_parse(",framing=on", &req, err, sizeof(err)) == -EINVAL);
	assert(cdn_ctl_parse("zoom=-1.0", &req, err, sizeof(err)) == -EINVAL);
	assert(cdn_ctl_parse("zoom=nan", &req, err, sizeof(err)) == -EINVAL);
	assert(cdn_ctl_parse("zoom=inf", &req, err, sizeof(err)) == -EINVAL);
	assert(cdn_ctl_parse("background=replace:", &req, err, sizeof(err)) == -EINVAL);
	assert(cdn_ctl_parse("status,framing=on", &req, err, sizeof(err)) == -EINVAL);
}

static void test_match_node(void)
{
	assert(cdn_ctl_match_node("output", "aurora_camera_denoise.v4l2_input.platform-48c000000.isp",
				  "v4l2_input.platform-48c000000.isp", NULL));
	assert(!cdn_ctl_match_node("input", "aurora_camera_denoise.input",
				   "v4l2_input.platform-48c000000.isp", NULL));
	assert(!cdn_ctl_match_node("output", "aurora_camera_denoise.work.v4l2_input.platform-48c000000.isp",
				   NULL, NULL));
	assert(cdn_ctl_match_node("output", "aurora_camera_denoise.work.v4l2_input.platform-48c000000.isp",
				  NULL, "work"));
	assert(!cdn_ctl_match_node("output", "aurora_camera_denoise.work2.v4l2_input.platform-48c000000.isp",
				   NULL, "work"));
}

static void test_props_roundtrip(void)
{
	struct cdn_ctl_state cur = {
		.framing_supported = true,
		.zoom_min = 1.0f,
		.zoom_max = 3.0f,
		.zoom_default = 1.5f,
		.have_props = true,
		.framing = false,
		.zoom = 0.0f,
		.background = "off",
	};
	struct cdn_ctl_req req;
	struct cdn_ctl_state exp, parsed = { 0 };
	uint8_t buf[1024];
	struct spa_pod_builder b = SPA_POD_BUILDER_INIT(buf, sizeof(buf));
	int err_code = 0;
	char err[128];
	const struct spa_pod *pod;

	/* Toggle off -> on + fixed zoom */
	assert(cdn_ctl_parse("framing=toggle,zoom=2.0", &req, err, sizeof(err)) == 0);
	pod = cdn_ctl_build_props(&req, &cur, &b, &exp, &err_code, err, sizeof(err));
	assert(pod && err_code == 0);
	assert(exp.framing == true && fabsf(exp.zoom - 2.0f) < 1e-6f);
	assert(cdn_ctl_parse_props(pod, &parsed) == 0);
	assert(parsed.have_props && parsed.framing == true && fabsf(parsed.zoom - 2.0f) < 1e-6f);
	assert(cdn_ctl_state_matches(&req, &exp, &parsed));

	/* Mismatch detection */
	parsed.framing = false;
	assert(!cdn_ctl_state_matches(&req, &exp, &parsed));

	/* Toggle on -> off */
	cur.framing = true;
	b = SPA_POD_BUILDER_INIT(buf, sizeof(buf));
	assert(cdn_ctl_parse("framing=toggle", &req, err, sizeof(err)) == 0);
	pod = cdn_ctl_build_props(&req, &cur, &b, &exp, &err_code, err, sizeof(err));
	assert(pod && err_code == 0 && exp.framing == false);

	/* Reject framing=on when board/plugin unsupported */
	cur.framing = false;
	cur.framing_supported = false;
	b = SPA_POD_BUILDER_INIT(buf, sizeof(buf));
	assert(cdn_ctl_parse("framing=on", &req, err, sizeof(err)) == 0);
	pod = cdn_ctl_build_props(&req, &cur, &b, &exp, &err_code, err, sizeof(err));
	assert(!pod && err_code == -ENOTSUP);

	/* Allow framing=off even when framing_supported is false */
	b = SPA_POD_BUILDER_INIT(buf, sizeof(buf));
	assert(cdn_ctl_parse("framing=off", &req, err, sizeof(err)) == 0);
	pod = cdn_ctl_build_props(&req, &cur, &b, &exp, &err_code, err, sizeof(err));
	assert(pod && err_code == 0 && exp.framing == false);

	/* Reject zoom out of bounds */
	cur.framing_supported = true;
	b = SPA_POD_BUILDER_INIT(buf, sizeof(buf));
	assert(cdn_ctl_parse("zoom=3.5", &req, err, sizeof(err)) == 0);
	pod = cdn_ctl_build_props(&req, &cur, &b, &exp, &err_code, err, sizeof(err));
	assert(!pod && err_code == -ERANGE);

	/* Reject background=replace without path */
	b = SPA_POD_BUILDER_INIT(buf, sizeof(buf));
	assert(cdn_ctl_parse("background=replace", &req, err, sizeof(err)) == 0);
	pod = cdn_ctl_build_props(&req, &cur, &b, &exp, &err_code, err, sizeof(err));
	assert(!pod && err_code == -EINVAL);
}

int main(void)
{
	test_parse();
	test_match_node();
	test_props_roundtrip();
	printf("test_ctl: all checks passed\n");
	return 0;
}

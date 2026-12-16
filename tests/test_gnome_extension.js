// SPDX-License-Identifier: MIT
// Unit tests for the Center Stage GNOME Shell extension helpers and metadata.

import Gio from 'gi://Gio';
import GLib from 'gi://GLib';

import {
    framingControlArg,
    parseCtlStatus,
    subtitleForState,
} from '../gnome-shell/center-stage@aurorasilicon.org/status.js';

function assert(cond, msg) {
    if (!cond)
        throw new Error(`Assertion failed: ${msg}`);
}

function testEmptyAndMalformed() {
    let st = parseCtlStatus('');
    assert(st.supported === false, 'empty supported');
    assert(st.active === false, 'empty active');
    assert(st.nodeCount === 0, 'empty nodeCount');
    assert(subtitleForState(st) === null, 'empty subtitle');

    st = parseCtlStatus('noise line\nfoo=bar\n');
    assert(st.supported === false && st.nodeCount === 0, 'malformed ignored');
}

function testUnsupportedMac() {
    const out = 'node=52 name=aurora_camera_denoise.v4l2_input.isp source=/dev/video0 framing.supported=false framing=off zoom=0.000 zoom.min=1.000 zoom.max=1.000 zoom.default=1.000 background=off\n';
    const st = parseCtlStatus(out);
    assert(st.nodeCount === 1, 'unsupported nodeCount');
    assert(st.supported === false, 'unsupported supported');
    assert(st.active === false, 'unsupported active');
    assert(subtitleForState(st) === null, 'unsupported subtitle');
}

function testSupportedAndMultiNode() {
    const offOut = [
        'node=203 name=aurora_camera_denoise.v4l2_input.platform-48c000000.isp source=/dev/video0 framing.supported=true framing=off zoom=0.000 zoom.min=1.000 zoom.max=3.000 zoom.default=1.500 background=off',
        'node=176 name=aurora_camera_denoise.v4l2_input.platform-48c000000.isp.2 source=/dev/video1 framing.supported=true framing=off zoom=0.000 zoom.min=1.000 zoom.max=3.000 zoom.default=1.500 background=off',
    ].join('\n');
    let st = parseCtlStatus(offOut);
    assert(st.nodeCount === 2, 'multi nodeCount');
    assert(st.supported === true, 'multi supported');
    assert(st.active === false, 'multi off');
    assert(subtitleForState(st) === null, 'off subtitle null');
    assert(framingControlArg(st.active) === 'framing=on', 'off -> framing=on');

    const onAuto = 'node=203 name=aurora_camera_denoise.v4l2_input.isp source=/dev/video0 framing.supported=true framing=on zoom=0.000 zoom.min=1.000 zoom.max=3.000 zoom.default=1.500 background=off\n';
    st = parseCtlStatus(onAuto);
    assert(st.supported === true && st.active === true, 'on auto active');
    assert(st.zoom === 0, 'on auto zoom 0');
    assert(subtitleForState(st) === 'Auto', 'on auto subtitle');
    assert(framingControlArg(st.active) === 'framing=off', 'on -> framing=off');

    const onFixed = 'node=203 name=aurora_camera_denoise.v4l2_input.isp source=/dev/video0 framing.supported=true framing=on zoom=2.250 zoom.min=1.000 zoom.max=3.000 zoom.default=1.500 background=off\n';
    st = parseCtlStatus(onFixed);
    assert(st.supported === true && st.active === true, 'on fixed active');
    assert(Math.abs(st.zoom - 2.25) < 1e-6, 'on fixed zoom');
    assert(subtitleForState(st) === '2.3x', 'on fixed subtitle');
}

function testMetadata() {
    const metaPath = ARGV[0];
    assert(metaPath && metaPath.length > 0, 'metadata.json path passed as argv[0]');
    const [ok, bytes] = GLib.file_get_contents(metaPath);
    assert(ok, 'read metadata.json');
    const text = new TextDecoder('utf-8').decode(bytes);
    const meta = JSON.parse(text);
    assert(meta.uuid === 'center-stage@aurorasilicon.org', 'uuid');
    assert(typeof meta.name === 'string' && meta.name.length > 0, 'name');
    assert(Array.isArray(meta['shell-version']) && meta['shell-version'].includes('50'), 'shell-version');
    assert(!meta['session-modes'] || !meta['session-modes'].includes('gdm'), 'no gdm session mode');

    // Verify metadata file exists in expected directory layout alongside extension.js
    const dir = Gio.File.new_for_path(metaPath).get_parent();
    assert(dir.get_child('extension.js').query_exists(null), 'extension.js exists');
    assert(dir.get_child('status.js').query_exists(null), 'status.js exists');
}

testEmptyAndMalformed();
testUnsupportedMac();
testSupportedAndMultiNode();
testMetadata();
print('test_gnome_extension: all checks passed');

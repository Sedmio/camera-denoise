#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Build the Neural Engine low-light program for one grid size.

The network works on the 2x2 space-to-depth grid of the luma plane (plane c
holds pixel (2y + c/2, 2x + c%2)): 1x1 4->32, depthwise 3x3, 1x1 32->32,
3x3 32->32, depthwise 3x3, 1x1 32->16, ReLU after all but the last, SAME
padding, bias everywhere. Output planes 0-3 are a residual in [0, 1] luma
units; planes 4-15 have zero weights.

Vane (formally verified ONNX -> HWX compiler, emits ABI v3 load sections directly):
  # H16G or H17 (0 B DRAM scratch across 1080p/720p/VGA via auto 1D/2D strips):
  build-model.py --weights data/ane/weights.bin --vane /path/to/vane
                 --target h16 --width 960 --height 540 --out data/ane/h16g-960x540
  build-model.py --weights data/ane/weights.bin --vane /path/to/vane
                 --target h17 --width 960 --height 540 --out data/ane/h17-960x540

Legacy mil-hwx-compiler path (H16G 960x540 only):
  build-model.py --weights data/ane/weights.bin --mil-hwxc PATH
                 --sections PATH/h16-sections.py --width 960 --height 540
                 --out data/ane/h16g-960x540

h16-sections.py builds the four host-built ABI v3 load sections from the HWX
(Linux tools/testing/selftests/drivers/ane); --vane emits them via --emit-sections.
"""
import argparse
import pathlib
import shutil
import struct
import subprocess
import sys
import tempfile

LAYERS = [  # cin, cout, kernel, groups, relu
    (4, 32, 1, 1, True), (32, 32, 3, 32, True), (32, 32, 1, 1, True),
    (32, 32, 3, 1, True), (32, 32, 3, 32, True), (32, 16, 1, 1, False)]


def split_weights(data):
    out, at = [], 0
    for ci, co, k, g, _ in LAYERS:
        n = co * (ci // g) * k * k * 2
        out.append((data[at:at + n], data[at + n:at + n + co * 2]))
        at += n + co * 2
    if at != len(data):
        raise SystemExit(f'weights: {len(data)} bytes, the network needs {at}')
    return out


def _enc_varint(v):
    if v < 0:
        v &= (1 << 64) - 1
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _f_varint(n, v):
    return _enc_varint((n << 3) | 0) + _enc_varint(v)


def _f_bytes(n, b):
    return _enc_varint((n << 3) | 2) + _enc_varint(len(b)) + b


def _onnx_tensor_fp16(name, dims, raw):
    return (b''.join(_f_varint(1, d) for d in dims) + _f_varint(2, 10) +
            _f_bytes(8, name.encode()) + _f_bytes(9, raw))


def _onnx_vi_fp16(name, dims):
    shape = b''.join(_f_bytes(1, _f_varint(1, d)) for d in dims)
    return _f_bytes(1, name.encode()) + _f_bytes(2, _f_bytes(1, _f_varint(1, 10) + _f_bytes(2, shape)))


def _onnx_attr_int(name, v):
    return _f_bytes(1, name.encode()) + _f_varint(3, v) + _f_varint(20, 2)


def _onnx_attr_ints(name, vs):
    return _f_bytes(1, name.encode()) + b''.join(_f_varint(8, v) for v in vs) + _f_varint(20, 7)


def _onnx_node(op, ins, outs, attrs, name):
    return (b''.join(_f_bytes(1, i.encode()) for i in ins) +
            b''.join(_f_bytes(2, o.encode()) for o in outs) +
            _f_bytes(3, name.encode()) + _f_bytes(4, op.encode()) +
            b''.join(_f_bytes(5, a) for a in attrs))


def build_onnx(width, height, parts):
    """Build self-contained static-shape FP16 ONNX (opset 20) for Vane."""
    nodes, inits, cur = [], [], 'x'
    for i, ((ci, co, k, g, relu), (wb, bb)) in enumerate(zip(LAYERS, parts)):
        wname, bname = f'W{i}', f'B{i}'
        inits.append(_onnx_tensor_fp16(wname, [co, ci // g, k, k], wb))
        inits.append(_onnx_tensor_fp16(bname, [co], bb))
        pad = k // 2
        attrs = [
            _onnx_attr_ints('kernel_shape', [k, k]),
            _onnx_attr_ints('strides', [1, 1]),
            _onnx_attr_ints('dilations', [1, 1]),
            _onnx_attr_ints('pads', [pad, pad, pad, pad]),
            _onnx_attr_int('group', g),
        ]
        cout_name = f'c{i}' if relu else 'y'
        nodes.append(_onnx_node('Conv', [cur, wname, bname], [cout_name], attrs, f'conv{i}'))
        cur = cout_name
        if relu:
            rname = f'r{i}'
            nodes.append(_onnx_node('Relu', [cur], [rname], [], f'relu{i}'))
            cur = rname
    graph = (b''.join(_f_bytes(1, n) for n in nodes) +
             _f_bytes(2, f'camera_denoise_{width}x{height}'.encode()) +
             b''.join(_f_bytes(5, t) for t in inits) +
             _f_bytes(11, _onnx_vi_fp16('x', [1, 4, height, width])) +
             _f_bytes(12, _onnx_vi_fp16('y', [1, 16, height, width])))
    return _f_varint(1, 9) + _f_bytes(7, graph) + _f_bytes(8, _f_bytes(1, b'') + _f_varint(2, 20))


def blobfile(parts):
    """BLOBFILE v2: a 64-byte header, then a 64-byte record and the 64-aligned payload per constant."""
    out = bytearray(struct.pack('<II', 1, 2) + bytes(56))
    offsets = []
    for payload in parts:
        meta = len(out)
        out += struct.pack('<IIQQ', 0xDEADBEEF, 1, len(payload), meta + 64) + bytes(40)
        out += payload + bytes((-len(payload)) % 64)
        offsets.append(meta)
    return bytes(out), offsets


def mil(width, height, offsets):
    ref = 'BLOBFILE(path = string("@model_path/weights/weight.bin"), offset = uint64({}))'
    body, cur = [], 'x'
    for i, (ci, co, k, g, relu) in enumerate(LAYERS):
        shape = f'[1, {co}, {height}, {width}]'
        body += [
            f'    string pt{i} = const()[name = string("pt{i}"), val = string("same")];',
            f'    tensor<int32, [2]> st{i} = const()[name = string("st{i}"), val = tensor<int32, [2]>([1, 1])];',
            f'    tensor<int32, [4]> pd{i} = const()[name = string("pd{i}"), val = tensor<int32, [4]>([0, 0, 0, 0])];',
            f'    tensor<int32, [2]> dl{i} = const()[name = string("dl{i}"), val = tensor<int32, [2]>([1, 1])];',
            f'    int32 gp{i} = const()[name = string("gp{i}"), val = int32({g})];',
            f'    tensor<fp16, [{co}, {ci // g}, {k}, {k}]> W{i} = const()[name = string("W{i}"), '
            f'val = tensor<fp16, [{co}, {ci // g}, {k}, {k}]>({ref.format(offsets[2 * i])})];',
            f'    tensor<fp16, [{co}]> B{i} = const()[name = string("B{i}"), '
            f'val = tensor<fp16, [{co}]>({ref.format(offsets[2 * i + 1])})];',
            f'    tensor<fp16, {shape}> c{i} = conv(bias = B{i}, dilations = dl{i}, groups = gp{i}, '
            f'pad = pd{i}, pad_type = pt{i}, strides = st{i}, weight = W{i}, x = {cur})[name = string("conv{i}")];',
        ]
        cur = f'c{i}'
        if relu:
            body.append(f'    tensor<fp16, {shape}> r{i} = relu(x = {cur})[name = string("relu{i}")];')
            cur = f'r{i}'
    return ('program(1.3)\n[buildInfo = dict<string, string>({})]\n{\n'
            f'  func main<ios18>(tensor<fp16, [1, 4, {height}, {width}]> x) {{\n' + '\n'.join(body) +
            f'\n  }} -> ({cur});\n}}\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--weights', type=pathlib.Path, required=True)
    compiler = ap.add_mutually_exclusive_group(required=True)
    compiler.add_argument('--vane', help='Path to formally verified vane compiler binary')
    compiler.add_argument('--mil-hwxc', help='Path to legacy mil-hwx-compiler binary')
    ap.add_argument('--target', choices=['h16', 'h17'], default='h17',
                    help='ANE generation for --vane (default: h17)')
    ap.add_argument('--strip-height', default='auto',
                    help='Vane --strip-height mode (default: auto)')
    ap.add_argument('--sections', help='Path to h16-sections.py (required for --mil-hwxc; optional override for --vane)')
    ap.add_argument('--width', type=int, required=True)
    ap.add_argument('--height', type=int, required=True)
    ap.add_argument('--out', type=pathlib.Path, required=True)
    a = ap.parse_args()
    if a.mil_hwxc and not a.sections:
        ap.error('--sections is required with --mil-hwxc')
    parts = split_weights(a.weights.read_bytes())
    sec_names = ('generic.bin', 'operation.bin', 'procedure.bin', 'text-properties.bin')
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = pathlib.Path(tmp)
        if a.vane:
            onnx_path = tmp_p / 'model.onnx'
            onnx_path.write_bytes(build_onnx(a.width, a.height, parts))
            out_dir = tmp_p / 'vane_out'
            cmd = [a.vane, 'compile-onnx', '--target', a.target, '--model', str(onnx_path),
                   '--strip-height', str(a.strip_height), '--out-dir', str(out_dir)]
            if not a.sections:
                cmd.append('--emit-sections')
            subprocess.run(cmd, check=True)
            hwx_src = out_dir / 'program.hwx'
            if not hwx_src.is_file():
                raise SystemExit(f'expected single-stage {hwx_src}')
            a.out.mkdir(parents=True, exist_ok=True)
            shutil.copy(hwx_src, a.out / 'model.hwx')
            if not a.sections:
                for name in sec_names:
                    src_f = out_dir / name
                    if not src_f.is_file():
                        raise SystemExit(f'expected section file {src_f}')
                    shutil.copy(src_f, a.out / name)
        else:
            data, offsets = blobfile([p for pair in parts for p in pair])
            src = tmp_p / 'src'
            (src / 'weights').mkdir(parents=True)
            (src / 'weights' / 'weight.bin').write_bytes(data)
            (src / 'model.mil').write_text(mil(a.width, a.height, offsets))
            subprocess.run([a.mil_hwxc, '--target', 'H16G', '--format', 'hwx', '--schedule', 'linked',
                            '--mil', str(src / 'model.mil'), '--model-root', str(src),
                            '--output', str(tmp_p / 'out')], check=True)
            objects = sorted((tmp_p / 'out').rglob('*.hwx'))
            if len(objects) != 1:
                raise SystemExit(f'expected one program, got {len(objects)}')
            a.out.mkdir(parents=True, exist_ok=True)
            shutil.copy(objects[0], a.out / 'model.hwx')
    if a.sections:
        subprocess.run([sys.executable, a.sections, '--hwx', str(a.out / 'model.hwx'), '--out-dir', str(a.out)],
                       check=True)
    print(f'{a.out}: model.hwx and the four load sections')


if __name__ == '__main__':
    main()

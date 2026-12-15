# Neural Engine backend

The filter does not know how a frame gets denoised. It hands each NV12 frame to a backend through `struct cdn_backend_ops` in `src/backend.h` and blends nothing itself, so a model on the Neural Engine replaces the CPU code without touching the trigger, the config or the PipeWire side.

## The interface

    void *create(int width, int height, int threads);
    int   process(void *state, const struct cdn_frame *in, struct cdn_frame *out,
                  const struct cdn_frame_info *info, float strength);
    void  reset(void *state);
    float noise_sigma(void *state);
    void  destroy(void *state);

- `create` returns NULL when the backend cannot run here (no device, no permission, size outside the compiled model). The filter then uses the CPU backend, so a missing or busy Neural Engine never breaks the camera.
- `process` gets an NV12 frame in cached memory and writes the result to `out`. With `temporal = on` (the default) that input is already the temporal filter's output, so the model refines a cleaner frame. `strength` (0 to 1) is the trigger's fade, apply it as `in + strength * (denoised - in)`. `info` carries the sensor gain and exposure of the frame, which a model can take as a noise level input.
- `reset` drops temporal state, called when the filter passes frames through or the stream restarts.
- `noise_sigma` is optional, for logging.

A backend returns a negative errno from `process` to have that frame passed through.

## Loading

With `backend = auto` (the default) the filter tries each name in `prefer` (default `ane`) and loads `cdn-backend-<name>.so` from the library directory the filter was built with (`<libdir>/aurora-camera-denoise/`, so `/usr/lib64/...` on Fedora and `/usr/lib/...` on Arch), which must export

    const struct cdn_backend_ops *cdn_backend_entry(void);

returning an ops table with `abi = CDN_BACKEND_ABI`. `backend = ane` forces it, `backend = cpu` skips it. The plugin is its own package, so the filter never links the Neural Engine runtime.

## The ANE backend

`cdn-backend-ane.so` (src/ane/backend_ane.c) runs a small open CNN on the luma plane:

- The network works on the 2x2 space-to-depth grid of the frame, so a 1920x1080 frame is 4 planes of 960x540 (plane c holds pixel (2y + c/2, 2x + c%2)). Layers: 1x1 4->32, depthwise 3x3, 1x1 32->32, 3x3 32->32, depthwise 3x3, 1x1 32->16, ReLU after all but the last. Output planes 0-3 are a residual; the result is `in + strength * residual`. Chroma passes through.
- The host does the space-to-depth, the residual add and the depth-to-space inside the u8/fp16 conversion it needs anyway, so the program on the ANE is only the six convolutions.
- The program is built from `data/ane/weights.bin` with `tools/ane/build-model.py` using [vane](https://github.com/aurora-silicon/vane) (formally verified ONNX-to-HWX compiler; emits the four ABI v3 load sections directly via `--emit-sections`). All six shipped programs (`h16g-{960x540,640x360,320x240}` and `h17-{960x540,640x360,320x240}`) are compiled by Vane; `build-model.py` retains a legacy `--mil-hwxc` path for A/B comparison. Each package lives in `<datadir>/aurora-camera-denoise/ane/<h16g|h17>-<W>x<H>/` with the four load sections the Linux driver (accel/ane, ABI 3) needs. `CDN_ANE_MODEL_DIR` points elsewhere for testing.
- `create` returns NULL without an H16/H17 ANE node, without a program for the grid size (`960x540`, `640x360`, and `320x240` ship for both H16G and H17), or when the load fails; the filter then keeps the temporal stage alone.

The weights were trained on our own camera clips from a MacBook Neo: inputs are single frames and the temporal filter's output, the target is the clip's mean over 60 frames, moving areas are masked out. On held-out frames of those clips, static areas improve from 32.7 to 38.7 dB PSNR after the temporal stage and from 29.7 to 37.9 dB on raw frames. That is two clips of one dim scene, so more scenes are the next step.

On the MacBook Pro (M4 Pro, H16G) the 960x540 program runs in 3.8 ms of ANE time. Through `aurora-camera-denoise-bench` on 1080p frames the plugin's output is within one code value of a CPU reference of the same network (98% exact). Where the driver maps the program's surfaces (accel minor 1), the plugin converts the frame straight into the input surface, reads only the four residual planes of the output, and runs each request in place: paced at 30 fps that is 2.7 ms of CPU per frame and 6.4 ms of latency. With copies (older drivers, or `CDN_ANE_COPY=1`) it is 7.9 to 10.1 ms and 12 to 14 ms; both give the same output. The stage only runs above the board's low-light levels.

All six Vane-compiled packages run with **0 B DRAM scratch** (100% L2-resident via automatic 1D H-strips at 720p/VGA and single-stage 2D `W x H` strip cascades at 1080p), match `sim-hwx` bit-for-bit (0 ULP exact), produce identical output hashes across H16G and H17, match the previous `mil-hwx-compiler` H16G 1080p binary bit-for-bit on NV12 output, and run with zero kernel warnings:

- **MacBook Air (M4 / T8132, H16G):** pure ANE execution is 3.93 ms median (min 3.84 ms, p95 3.94-3.96 ms) at 1080p (`960x540`, 240 tasks, 0 B scratch — faster than `mil-hwx-compiler`'s 4.03 ms median / 66.4 MiB scratch), 1.66 ms at 720p (`640x360`, 0 B scratch), and 0.58 ms at VGA (`320x240`, 0 B scratch). End-to-end through `aurora-camera-denoise-bench` paced at 30 fps in place: 7.75 ms p50 (p95 7.78-7.81 ms, max 7.81-7.84 ms) / 12.4-12.5% CPU at 1080p (beating `mil-hwx-compiler`'s 7.94 ms p50 / p95 7.98-8.10 ms / max 7.99-8.15 ms, vs. 18.12 ms / 47.8% CPU on the CPU backend), 3.46 ms p50 / 5.7% CPU at 720p (vs. 9.98 ms / 26.8% CPU), and 1.18 ms p50 / 2.1% CPU at VGA (vs. 3.56 ms / 9.8% CPU) — 3.8x-4.7x lower CPU and 2.3x-3.0x lower latency than the CPU backend across all three sizes, with bit-identical NV12 output vs. `mil-hwx-compiler` and `CDN_ANE_COPY=1`.
- **MacBook Neo (J700 / T8140, H17):** pure ANE execution (50-run min / DVFS-active) is 3.49-3.63 ms min (median 6.16-7.34 ms, p95 12.31-13.19 ms) at 1080p (`960x540`, 240 tasks, 0 B scratch — down from 4.16-4.25 ms min / 1.1 MiB scratch with 1D H-strips), 1.60 ms min at 720p (`640x360`, 0 B scratch), and 0.55 ms min at VGA (`320x240`, 0 B scratch). Paced at 30 fps in place: 9.58-13.18 ms p50 (p95 15.34-15.42 ms) / 10.5-10.6% CPU at 1080p (vs. 11.37 ms p50 / 20.5% copy, 11.82 ms / 32.9% CPU backend; DVFS-dependent), 5.19 ms p50 / 5.7% CPU at 720p (vs. 16.0% CPU), and 2.31 ms p50 / 2.4% CPU at VGA (vs. 5.6% CPU) — 2.3x-3.1x lower CPU than the CPU backend, with bit-identical NV12 output across 2D/1D/copy modes.
- **MacBook Air (M5 / T8142, H17):** pure ANE execution (1D H-strip baseline) is 3.33 ms at 1080p, 1.30 ms at 720p, and 0.46 ms at VGA. Paced at 30 fps in place: 7.02 ms p50 / 14.4% CPU at 1080p (unpaced 6.08 ms; vs. 16.96 ms / 41.7% CPU backend), 3.11 ms p50 / 6.0% CPU at 720p (vs. 21.1% CPU), and 1.12 ms p50 / 2.3% CPU at VGA (vs. 7.4% CPU).

M1/M2 (H13/H14) have no program yet; on them `create` returns NULL.

# upydnet-esp-example

ESP-IDF reference application for the quantized µPyD-Net monocular depth
model. Loads the `.espdl` from a flash partition, runs inference on a
hardcoded test image, prints the depth map as ASCII art over UART, and
reports per-module + memory profiling.

Companion repo to
[`garagehq/upydnet-espdl`](https://github.com/garagehq/upydnet-espdl) — that
one has the conversion pipeline; this one is the runtime.

## Targets

- ESP32-S3 (Xtensa LX7 dual-core, octal PSRAM)
- ESP32-P4 (RISC-V dual-HP-core @ 400 MHz, hex PSRAM)

Both use the same `app_main.cpp`. The build picks the correct `.espdl`
from `models/` based on `IDF_TARGET`.

## Build

```bash
# 1. Source ESP-IDF v5.4+ once per shell:
. $IDF_PATH/export.sh

# 2. ESP32-S3:
idf.py set-target esp32s3
idf.py build
idf.py -p /dev/ttyUSB0 flash monitor

# 3. ESP32-P4:
idf.py set-target esp32p4
idf.py build
idf.py -p /dev/ttyUSB0 flash monitor
```

ESP-DL ≥ 3.3.1 (which is what `idf_component.yml` pulls) needs ESP-IDF
≥ 5.4 because it uses `MALLOC_CAP_SIMD` (a heap capability flag added
in IDF 5.4). 5.3 will hit a compile error in
`dl_image_process.cpp:516`. If you're stuck on 5.3 you can pin
`espressif/esp-dl` to `~3.1.0` instead, but you lose ESP32-P4
per-channel `Conv` quantization support.

## What you should see on UART

```
I (1234) upydnet: chip: ESP32-S3, 2 core(s), revision 0.2
I (1235) upydnet: free internal SRAM: 320512 B (313.0 KiB)
I (1235) upydnet: free PSRAM:         8388608 B (8192.0 KiB)
I (1236) upydnet: loading model from flash partition `model`...
I (1310) upydnet: running embedded test_values check (model->test()) ...
I (1382) upydnet: model->test() passed: on-device output matches host-side reference within tolerance.
I (1383) upydnet: input  tensor: size=6912, exponent=-7 (scale = 2^-7)
I (1384) upydnet: output tensor: size=2304, exponent=...
--- depth map (48x48, ASCII):
░░░░░░░░░░░░░▒▒▒▒▒▓▓▓▓▓▓▓▓▒▒▒░░░░ ...
... (47 more rows)
I (1822) upydnet: latency over 100 iters: mean=4321 us  stdev=42 us  ... (231.4 FPS at the mean)
I (1823) upydnet: ESP-DL profile:
... (per-module timings, memory layout summary)
```

The `model->test()` step compares on-device inference against the
reference input/output pair embedded at quantization time
(`export_test_values=True` in `scripts/quantize.py` of the conversion
repo). If it fails, the runtime is configured differently than the
quantization-time host run — almost always a wrong target chip / wrong
`.espdl` / wrong rounding mode.

## Wiring up a real camera

The example uses a hardcoded test image. Real deployments would feed a
live camera frame:

1. Bring up the camera via `esp_driver_cam` (OV2640, OV5640, GC0308 are
   common). Configure it to deliver RGB888 at any reasonable resolution.
2. Down-sample / center-crop to **48 × 48** RGB888 to match the model's
   input shape. Use `dl::image::resize_image()` or your own bilinear
   resampler — keep it small (the resampler should not dominate
   inference latency, which is on the order of a few ms).
3. Convert pixels to `[0, 1]` float and quantize to int8 with the
   model's input scale, exactly as `fill_input_from_test_image()` does
   in `app_main.cpp`. Or stage them via a `dl::TensorBase` of dtype
   float and use `model_input->assign(staging_tensor)`.
4. After `model->run()`, the output tensor is 48×48 INT8. Dequantize
   with `dl::dequantize(value, DL_SCALE(out->exponent))`. Render or
   feed downstream as needed.

A frame at 30 fps gives you ~33 ms / frame. The S3 build is well under
that budget per Phase 6 measurements; the P4 build is 2-3× faster.

## Citation

```bibtex
@article{nadalini2025multimodal,
  title   = {Multi-modal On-Device Learning for Monocular Depth Estimation
             on Ultra-low-power MCUs},
  author  = {Nadalini, Davide and Rusci, Manuele and Cereda, Elia and
             Benini, Luca and Conti, Francesco and Palossi, Daniele},
  journal = {arXiv preprint arXiv:2512.00086},
  year    = {2025}
}
```

<p align="center">
  <a href="https://eqisfit.com/?utm_source=github&utm_medium=readme&utm_campaign=tiny-sleep">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
      <source media="(prefers-color-scheme: light)" srcset="assets/logo-light.svg">
      <img alt="eQisfit" src="assets/logo-light.svg" width="180">
    </picture>
  </a>
</p>

# tiny-sleep

Compact 4-stage wrist sleep staging models from 522 bytes to 19.3 KB, with zero-dependency Swift and Kotlin runtimes and a portable Python runtime.

`tiny-sleep` predicts per-minute sleep stages (`0` awake, `1` core, `2` deep, `3` REM) from compact per-minute wrist heart rate and motion streams. The repository ships six pre-trained binary models: three 522-byte non-neural symbolic models (`B_F`, `B_T`, `M_H`) and three compact temporal convolutional networks (`BC_F`, `BG_T`, `AL_H`) sized between 8.6 KB and 19.3 KB. Every runtime produces identical minute-by-minute predictions on the public golden replay suite.

Weights are also mirrored on [Hugging Face](https://huggingface.co/CortexaAI/tiny-sleep).

## Benchmark results

All scores come from 5-fold subject cross-validation on PhysioNet SleepAccel (31 subjects, 13,404 full-night minutes and 12,827 session minutes). Median wall times cover one full recording on a single Apple M1 Max CPU thread in Python.

| Task | Model | Family | Bytes | Params | Kappa | Accuracy | Wake recall | Deep recall | REM recall | Median CPU (ms) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4-byte full night | `SleepTCN` baseline | TCN (FP16) | 70,216 | 35,108 | 0.486 | 68.75% | 42.77% | 59.25% | 67.69% | - |
| 4-byte full night | `B_F` | Symbolic + Viterbi | 522 | 254 | 0.492 | 68.76% | 47.67% | 60.66% | 65.51% | 2.5 |
| 4-byte full night | `BC_F` | TCN + session gate | 19,732 | 9,772 | 0.549 | 71.73% | 55.14% | 69.13% | 71.25% | 10.3 |
| 4-byte session | `SleepTCN` baseline | TCN (FP16) | 70,216 | 35,108 | 0.485 | 70.06% | 21.44% | 60.39% | 68.23% | - |
| 4-byte session | `B_T` | Symbolic + Viterbi | 522 | 254 | 0.489 | 69.89% | 32.68% | 62.29% | 66.46% | 2.4 |
| 4-byte session | `BG_T` | Int8 TCN fusion | 8,847 | 7,914 | 0.538 | 72.20% | 34.33% | 71.30% | 72.14% | 5.8 |
| 1-min HR session | `SleepTCN` baseline | TCN (FP16) | 67,656 | 33,828 | 0.396 | 65.48% | 9.90% | 52.63% | 57.63% | - |
| 1-min HR session | `M_H` | Symbolic + Viterbi | 522 | 254 | 0.464 | 68.46% | 14.99% | 57.62% | 69.22% | 2.3 |
| 1-min HR session | `AL_H` | 2-seed TCN + Viterbi | 14,183 | 7,032 | 0.500 | 70.14% | 14.84% | 69.34% | 71.19% | 3.4 |

Full-night onset and offset MAE improved from 8.87 and 4.26 minutes for baseline `SleepTCN` to 6.35 and 3.32 minutes for `BC_F`. Exact model metadata, tensor shapes, and SHA-256 digests live in `models/manifest.json`.

## Input contract

All models consume aligned 1-minute arrays for one complete night or sleep session. Whole-night rank normalization, interpolation, and symmetric filters require offline processing after the recording ends.

- `hr_spot`: spot heart rate in beats per minute (`uint8`). Values below 30 or at least 250 mark missing heart rate minutes.
- `mad_u8`: 1-minute mean absolute acceleration deviation (`uint8`). A value of `255` marks missing motion.
- `spike`: binary motion spike indicator (`0` or `1`, derived by thresholding peak acceleration at 150 mg).
- `ibi_proxy`: 1-minute inter-beat interval dispersion proxy (`uint8`). A value of `255` marks missing IBI dispersion.

Model selection depends on available channels and whether sleep boundaries are already known.

- Use `BC_F` (or 522-byte `B_F`) for an untrimmed 4-byte full-night recording. `BC_F` requires at least 202 minutes because its boundary gate inspects up to 100 minutes at each edge.
- Use `BG_T` (or 522-byte `B_T`) for a pre-delimited 4-byte sleep session of at least 2 minutes.
- Use `AL_H` (or 522-byte `M_H`) for a pre-delimited session that contains only `hr_spot`.

## Quickstart

### Python

Install the package from `python/`. The runtime requires only `numpy` and `scipy`.

```bash
pip install ./python
```

Score a recording from Python or the command line.

```python
import json
from pathlib import Path
from tiny_sleep import ModelId, predict

golden = json.loads(Path("fixtures/golden_replay.json").read_text())
sample = golden["cases"][0]

result = predict(ModelId.BC_F, sample)
print(result.counts, result.crop_start, result.crop_end)
```

Run the Python golden parity tests from the repository root.

```bash
PYTHONPATH=python python3 -m unittest discover -s python/tests -v
```

### Swift

The Swift package in `swift/` uses only `Foundation` and targets macOS 13 and iOS 16 or newer.

```swift
import Foundation
import TinySleep

let weightsURL = URL(fileURLWithPath: "models/BG_T.bin")
let input = SleepInput(
    hrSpot: hrSpot,
    madU8: madU8,
    spike: spike,
    ibiProxy: ibiProxy
)
let prediction = try TinySleepStager.predict(
    model: .bgSession4B,
    input: input,
    weightsURL: weightsURL
)
print(prediction.counts)
```

Run the Swift golden parity tests from `swift/`.

```bash
cd swift && swift test
```

### Kotlin

The Kotlin JVM package in `kotlin/` uses only the Kotlin standard library with no Android or ML runtime dependencies.

```kotlin
import ai.cortexa.tinysleep.SleepInput
import ai.cortexa.tinysleep.SleepModelId
import ai.cortexa.tinysleep.TinySleepStager
import java.nio.file.Path

val input = SleepInput.fromIntArrays(
    hrSpot = hrSpot,
    madU8 = madU8,
    spike = spike,
    ibiProxy = ibiProxy
)
val prediction = TinySleepStager.predict(
    model = SleepModelId.BG_T,
    input = input,
    weightsPath = Path.of("models/BG_T.bin")
)
println(prediction.counts.contentToString())
```

Run the Kotlin golden parity tests from `kotlin/`.

```bash
cd kotlin && gradle test
```

## Binary weight format

Each file in `models/` stores ordered tensors with no external graph schema.

1. A 4-byte ASCII magic header: `SLP1` for FP16 tensors, or `SLQ1` when 3D convolution kernels use signed `int8` quantization.
2. Repeated tensor records until end of file:
   - One header byte. Bits 0 to 6 hold the tensor rank `d` (`d > 0`). Bit 7 is `1` when the tensor is quantized.
   - `d` little-endian `uint16` dimension lengths (`shape[0]`, ..., `shape[d - 1]`).
   - If bit 7 is `0`, `prod(shape)` little-endian IEEE 754 `float16` values in row-major C order.
   - If bit 7 is `1`, `shape[0]` little-endian `float16` per-output-channel scales followed by `prod(shape)` signed `int8` values. Multiply each channel by its scale before inference.

All three unpackers validate header magic, rank, positive dimensions, integer overflow, and exact remaining byte counts before reading tensor payloads.

## Repository layout

- `models/`: six frozen `.bin` weight files and `manifest.json` with SHA-256 digests, tensor shapes, and CV metrics.
- `fixtures/golden_replay.json`: 30 replay test cases covering five public PhysioNet SleepAccel recordings across all six models.
- `python/`: standalone `tiny_sleep` package, CLI, and parity tests.
- `swift/`: standalone `TinySleep` SwiftPM package and parity tests.
- `kotlin/`: standalone `ai.cortexa.tinysleep` Gradle JVM package and parity tests.
- `assets/`: brand vector marks and square avatar.

## Limitations

- **Selection optimism.** Cross-validation scores come from 91 exploratory evaluations across 59 recipes on the same 31 PhysioNet SleepAccel subjects. These numbers carry selection bias until replicated on an independent polysomnography cohort, for example DREAMT.
- **Low wake recall without motion.** Heart-rate-only models `AL_H` and `M_H` achieve 14.84% and 14.99% wake recall because quiet wakefulness looks similar to light sleep without movement data.
- **Measured CPU environment.** Reported timings measure single-threaded Python CPU inference on an Apple M1 Max and exclude disk I/O and weight loading. Native mobile latencies depend on device hardware.
- **Not a medical device.** This repository provides research and engineering software. It is not validated or cleared to diagnose, treat, or monitor any medical condition.

## License and attribution

Code and trained model weights are licensed under the Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

Model weights and golden replay fixtures are derived from the PhysioNet SleepAccel dataset under ODC-By v1.0:

> Walch, O. (2019). Motion and heart rate from a wrist-worn wearable and labeled sleep from polysomnography (version 1.0.0). PhysioNet. https://doi.org/10.13026/hmhs-py35

---

Maintained by Cortexa AI. Built with support from [eQisfit](https://eqisfit.com/?utm_source=github&utm_medium=readme&utm_campaign=tiny-sleep).

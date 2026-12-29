---
license: apache-2.0
library_name: generic
tags:
  - sleep-staging
  - wearables
  - time-series
  - tcn
  - tinyml
  - on-device
  - heart-rate
  - actigraphy
  - sleepaccel
---

<p align="center">
  <a href="https://eqisfit.com/?utm_source=huggingface&utm_medium=model_card&utm_campaign=tiny-sleep">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
      <source media="(prefers-color-scheme: light)" srcset="assets/logo-light.svg">
      <img alt="eQisfit" src="assets/logo-light.svg" width="180">
    </picture>
  </a>
</p>

# tiny-sleep

Compact 4-stage wrist sleep staging models sized from 522 bytes to 19.3 KB for deterministic on-device inference.

Source code, portable Python, Swift, and Kotlin runtimes, and golden parity tests live on [GitHub](https://github.com/Cortexa-AI/tiny-sleep).

## Model details

`tiny-sleep` assigns each minute of a wrist wearable recording to one of four stages: `0` awake, `1` core, `2` deep, or `3` REM. Each model runs offline on aligned 1-minute arrays after computing fixed per-minute signal transforms. Models `B_F`, `B_T`, and `M_H` use a ridge-regularized linear classifier with Viterbi decoding. Models `BC_F`, `BG_T`, and `AL_H` use dilated temporal convolutional networks with Viterbi or forward-backward marginal decoding.

| Property | Value |
|---|---|
| Developer | Cortexa AI |
| License | Apache 2.0 |
| Training dataset | PhysioNet SleepAccel v1.0.0 (31 subjects, ODC-By v1.0) |
| Weight format | `SLP1` (FP16) and `SLQ1` (int8 convolution kernels with FP16 channel scales) |
| Reference runtimes | Python (`numpy` and `scipy`), Swift (`Foundation` only), Kotlin JVM (stdlib only) |

## Benchmark results

Metrics report 5-fold subject cross-validation on PhysioNet SleepAccel (31 subjects). Timings report median single-threaded Python CPU wall time per recording on an Apple M1 Max.

| Task | Model | Architecture | Bytes | Params | Kappa | Accuracy | Wake recall | Deep recall | REM recall | Median CPU (ms) |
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

Full SHA-256 digests and tensor shapes appear in `models/manifest.json`.

## Usage

Install the Python package from the [GitHub repository](https://github.com/Cortexa-AI/tiny-sleep) and load a `.bin` file directly.

```python
from tiny_sleep import ModelId, predict

recording = {
    "hr_spot": hr_spot,      # 1-minute BPM (values < 30 or >= 250 mean missing)
    "mad_u8": mad_u8,        # 1-minute motion MAD (255 means missing)
    "spike": spike,          # binary 0 or 1 motion spike (peak_mg >= 150)
    "ibi_proxy": ibi_proxy,  # 1-minute IBI dispersion proxy (255 means missing)
}

result = predict(ModelId.BG_T, recording, weights_path="models/BG_T.bin")
print(result.stages, result.counts)
```

For Swift and Kotlin examples, see the [repository README](https://github.com/Cortexa-AI/tiny-sleep#quickstart).

## Limitations

- Exploratory selection across 91 evaluations on 31 subjects introduces selection optimism. Independent validation on an external polysomnography cohort, for example DREAMT, is required before generalizing accuracy claims.
- Heart-rate-only models (`AL_H`, `M_H`) have low wake recall (14.84% and 14.99%) when movement channels are absent.
- Inference requires the complete recording window because rank normalization, interpolation, and smoothing filters are bidirectional.
- These models are research and engineering software and are not a medical device.

## Citation

If you use these weights or fixtures, cite the upstream PhysioNet SleepAccel dataset (ODC-By v1.0):

```bibtex
@misc{walch2019sleepaccel,
  author       = {Walch, Olivia},
  title        = {Motion and heart rate from a wrist-worn wearable and labeled sleep from polysomnography (version 1.0.0)},
  year         = {2019},
  publisher    = {PhysioNet},
  doi          = {10.13026/hmhs-py35}
}
```

---

Maintained by Cortexa AI. Built with support from [eQisfit](https://eqisfit.com/?utm_source=huggingface&utm_medium=model_card&utm_campaign=tiny-sleep).

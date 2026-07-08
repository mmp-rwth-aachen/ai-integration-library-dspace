# Validation results

These are the results from the **real trained models** on the original battery
inner-temperature dataset (five architecture families selected by a multi-objective neural
architecture search). The trained checkpoints and the measured dataset are **not distributed**
with this repository (see the README's data-availability note); the numbers themselves are
reported here as results.

Three independent measurements are reported per family:

- **Import fidelity** — `max|MATLAB net − PyTorch reference|` on the reference input. Measures
  whether the import changed the math. *This is structure-determined and is reproduced by the
  synthetic examples.*
- **Accuracy vs measured** — RMSE (°C) of the de-normalized network output against the measured
  inner temperature over the full validation sequence. *Requires the trained model + dataset.*
- **Deployability** — whether the network generates library-free C (`DLTargetLibrary='none'`),
  and via which path. *Structure-determined.*

## Results

| Family | Params | Import route | Import fidelity (max abs err) | Accuracy vs measured (RMSE °C) | Deployability status |
|---|---|---|---|---|---|
| **tcn** (champion) | 6.2k | PyTorch | 1.2e-6 | **0.134** | ✅ **proven** — clean generic C, 0 external-lib includes, runtime match 9.5e-7 |
| **gru** | 3.8k | ONNX | 2.4e-7 | 0.130 | rebuild `HasStateInputs=false`; recurrent codegen to confirm |
| **cnn_gru** | 16.5k | ONNX | 2.4e-7 | 0.194 | GRU-family rebuild + conv front-end |
| **tiny_transformer** | 9.4k | ONNX (batch 1) | 4.8e-7 | 0.151 | custom-layer codegen — open (attention rebuild / upstream change) |
| **cnn1d** (legacy_cnn) | 70.1k | PyTorch | 2.4e-7 | 0.715 | conv-family rebuild (mechanical); weakest model, low priority |

## Reading the table

- **Every family imports to ~1e-6.** Import fidelity was never the bottleneck.
- **None was deployable as imported.** Each hit a distinct code-generation wall (ATEN custom
  layers for the PyTorch-route families; `HasStateInputs=true` for the ONNX GRU families; a
  custom encoder for the transformer). This is the "imports ≠ deploys" thesis, measured.
- **The champion (TCN) is proven end-to-end.** After the conv-family rebuild it generates clean,
  dependency-free C (0 external-library `#include`s) with a runtime numeric match of ~1e-6 to the
  MATLAB network — the full path from PyTorch checkpoint to embeddable C.

## Reproducibility

- **Import fidelity** is reproducible now with the shipped synthetic examples (see
  `examples/README.md`) — it does not depend on trained weights.
- **Deployability outcomes** (which family needs which rebuild, and that the TCN generates clean
  C) are reproducible with the synthetic examples plus the rebuild templates.
- **Accuracy-vs-measured** requires the trained checkpoints and the measured dataset, which are
  governed by the project's data agreement and are not part of this release. They are available
  from the authors subject to that agreement.

## Environment

MATLAB R2025b Update 5, Deep Learning Toolbox + PyTorch/ONNX converters (25.2.2 / 25.2.8),
MATLAB/Embedded Coder 25.2, MinGW-w64; Python 3.12 with torch 2.12.0 (CPU), onnx 1.21.0, scipy
1.17.1. See `python/requirements.txt` and the README compatibility matrix.

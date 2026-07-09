# AI Integration Library for dSPACE

**PyTorch → Simulink → library-free C for real-time embedded deployment.** This repository
provides **`pytorch2simulink`**: a methodology and toolset that converts a trained **PyTorch**
sequence model into a **Simulink** model that **Embedded Coder** turns into **library-free,
generic C** — the form you can compile onto a real-time embedded target (dSPACE SCALEXIO,
Speedgoat, bare-metal). Reliable across architecture families because it **chooses the import
route from a numerical validation** and supplies **rebuild templates** for the networks that
import faithfully but cannot generate code.

> **The thesis, in one line:** *"It imports" is not "it deploys."* Every network we studied
> imported to ~1e-6 of its PyTorch reference, yet **none** was deployable as imported — each hit
> a specific, documented code-generation wall. This repository is the reliability layer that
> closes that gap.

## Why this exists

MATLAB documents each *segment* of this path (the PyTorch/ONNX importers, the Predict block,
generic-C codegen). What no official example provides is the **end-to-end reliability**: what to
do when an importer emits auto-generated ATEN/custom layers that fail codegen, how to pick
between the PyTorch and ONNX importers without guessing, and how to prove the result is actually
embeddable. That gap — acknowledged only as caveats in forum answers — is the contribution here.

## How it works (two gates)

```
 PyTorch .pt ──► export contract (traced.pt + onnx + reference)   [Python]
             ──► import, auto-routed BY VALIDATION                 [MATLAB]   ── gate 1: import fidelity
             ──► rebuild from built-in layers if codegen-hostile   [MATLAB]
             ──► Simulink model → Embedded Coder, DLTargetLibrary='none'      ── gate 2: 0 external includes
             ──► library-free generic C   ◀── scope ends here
```

Full methodology: **[`docs/00_overview.md`](docs/00_overview.md)**.

## Quickstart

```bash
# Stage 1 (Python): make a data-free example and produce the export contract
pip install -r python/requirements.txt
python python/make_synthetic_examples.py
python python/export.py --ckpt examples/checkpoints/tcn_synthetic.pt --out examples/exported --name tcn
```
```matlab
% Stage 2 (MATLAB R2025b U5+): import by validation, build harness, check deployability
addpath('matlab');
R = nn2simulink('examples/checkpoints/tcn_synthetic.pt', 'OutDir','examples/exported');
C = codegen_check(R.netFile);     % generic-C codegen + zero-external-include assertion
disp(R.route); disp(R.fidelity); disp(C.message)
```

## What's inside

| Path | What |
|---|---|
| [`docs/`](docs/) | the methodology (start with `00_overview.md`) |
| [`python/`](python/) | export-contract producer (`export.py`), reference model classes (`models.py`), synthetic-example generator |
| [`matlab/`](matlab/) | validation-driven importer (`import_network_auto.m`), orchestrator (`nn2simulink.m`), deployability gate (`codegen_check.m`), rebuild templates |
| [`examples/`](examples/) | runnable, **data-free** case studies for all five families |
| [`results/`](results/) | validation numbers from the real trained models |
| [`skill/`](skill/) | a Claude Code skill that drives the whole procedure for an agent |

## Requirements

| Side | Needs |
|---|---|
| Python | Python 3.12, `torch` 2.12 (CPU), `onnx` 1.21, `scipy` 1.17 — see `python/requirements.txt` |
| MATLAB | **R2025b Update 5+**, Deep Learning Toolbox + free PyTorch & ONNX converter support packages, MATLAB/Embedded Coder + "MATLAB Coder Interface for Deep Learning Libraries", a C compiler (MinGW-w64 verified) |

Update 5 is required (the ONNX converter MEX was binary-incompatible in earlier R2025b updates).
The `skill/pytorch-to-simulink/references/version-matrix.md` covers R2026a and one version
discrepancy to verify in-product.

## Results snapshot

All five families import to ~1e-6; none deploys as imported. The champion **TCN** is proven
end-to-end to generate clean, dependency-free C (0 external-library includes, runtime match
~1e-6). Full table: [`results/validation_results.md`](results/validation_results.md).

## Data availability

This repository publishes a **conversion methodology and tooling**, not the proprietary battery
dataset or the models trained on it. The examples use **synthetic, random-weight** networks that
exercise every code path with zero proprietary content. The trained checkpoints and measured
sequences are governed by the project's data agreement and are available from the authors
subject to it.

## Citing

See [`CITATION.cff`](CITATION.cff). A DOI is minted per release via Zenodo.

## License

MIT — see [`LICENSE`](LICENSE). The bundled Claude skill is likewise MIT.

## Acknowledgements

Developed at MMP, RWTH Aachen University, within the RWTH × Korea "SCX" collaboration on
embedded AI for battery state estimation.

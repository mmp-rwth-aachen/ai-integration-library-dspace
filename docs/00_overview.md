# Overview — from a PyTorch checkpoint to embeddable C

This project converts a trained **PyTorch** sequence model into a **Simulink** model that
**Embedded Coder** turns into **library-free, generic C** — the form required to run on a
real-time embedded target (e.g. a dSPACE SCALEXIO or Speedgoat rig). It does this reliably
across several architecture families by **choosing the import route from a numerical
validation** and by supplying **rebuild templates** for the cases where an official importer
produces a network that imports faithfully but cannot generate code.

## The one-sentence thesis

> **"It imports" is not "it deploys."** Every network in our study imported to within ~1e-6 of
> its PyTorch reference, yet **none** was deployable as imported — each hit a specific,
> documented code-generation wall. This repository is the reliability layer that closes that
> gap.

## The representation chain

A `.pt` file is not a runnable model — it is weight tensors plus metadata. Getting from there
to a real-time binary crosses five tool worlds, and each boundary is a mandatory format change:

```
 state_dict (.pt)                       weights + architecture metadata (NOT a graph)
   │  (1) rebuild nn.Module + load_state_dict            [Python]
   ▼
 runnable nn.Module
   │  (2) torch.jit.trace + torch.onnx.export + reference dump   [Python]   ── the EXPORT CONTRACT
   ▼
 <name>_traced.pt / <name>.onnx  (+ <name>_ref.mat = numeric oracle)
   │  (3) importNetworkFromPyTorch OR importNetworkFromONNX      [MATLAB]   ── AUTO-ROUTED by validation
   ▼
 dlnetwork
   │  (4) gate #1: import fidelity vs the PyTorch reference
   │  (5) gate #2: accuracy vs measured data (optional, needs a dataset)
   │  (6) make codegen-ready: built-in layers + input layer     [MATLAB]   ── REBUILD TEMPLATE if needed
   ▼
 codegen-ready dlnetwork
   │  (7) assemble Simulink model: scale → window → Predict → de-norm   [Simulink]
   ▼
 final Simulink model
   │  (8) Embedded Coder, DLTargetLibrary='none'                 [Embedded Coder]  ── gate #3: 0 external includes
   ▼
 dependency-free generic C (weights compiled in)   ◀── THE SCOPE OF THIS PUBLICATION ENDS HERE
   ┄  (9) real-time build (ConfigurationDesk / Simulink Real-Time / …)  — see 06_realtime_outlook.md
```

Steps 1–8 are in scope. Step 9 (binding the C into a specific real-time product) is vendor
territory and is only sketched in `06_realtime_outlook.md`.

## What is automated vs. written once

| Tier | Scope | Effort |
|---|---|---|
| **Per-checkpoint** (fully automatic) | every retrain / new champion | zero — driven by the checkpoint's embedded architecture + the validation gates |
| **Per-family** (write once, reuse forever) | ≤ 5 architecture families | one small import branch + one rebuild template |
| **Genuinely open** | a custom layer with no built-in equivalent | a research item (e.g. transformer encoder codegen) |

The value of the tool is that the conversion logic is amortised over every future checkpoint,
while the only hand-written work is one template per *family* — never per model.

## What's in this repository

| Path | What |
|---|---|
| `docs/` | this methodology (start here) |
| `python/` | the export-contract producer (`export.py`), the reference model classes (`models.py`), and a synthetic-example generator |
| `matlab/` | the validation-driven importer (`import_network_auto.m`), the orchestrator (`nn2simulink.m`), the deployability gate (`codegen_check.m`), and rebuild templates |
| `examples/` | runnable, **data-free** case studies for all five families |
| `results/` | the validation numbers reported in the accompanying work |
| `skill/` | a Claude Code skill that drives the whole procedure for an agent |

## Read next

1. `01_export_contract.md` — the neutral artifacts the MATLAB side consumes, and how to make them for *your* model.
2. `02_import_routing.md` — the core idea: choose the importer by measurement.
3. `03_deployability.md` — why import fidelity is not enough, and the rebuild templates.
4. `05_codegen.md` — generating and verifying library-free C.
5. `troubleshooting.md` — the failure-signature catalogue.

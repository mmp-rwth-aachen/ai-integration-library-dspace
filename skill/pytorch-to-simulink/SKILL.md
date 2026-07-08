---
name: pytorch-to-simulink
description: >-
  Convert a trained PyTorch sequence model into a Simulink model that Embedded Coder turns into
  library-free, generic C for real-time embedded deployment (dSPACE SCALEXIO, Speedgoat,
  bare-metal). Use when the user wants to import a PyTorch or ONNX network into MATLAB/Simulink,
  generate deep-learning C code without third-party libraries (DLTargetLibrary='none'), or
  diagnose why an imported network (importNetworkFromPyTorch / importNetworkFromONNX) fails code
  generation — ATEN/custom layers, GRU HasStateInputs=true, batch-1 custom encoder, non-portable
  saved nets. Drives the two-gate procedure: validate the import numerically, then prove
  deployability by generating clean C.
license: MIT
---

# PyTorch → Simulink (embeddable C)

You are converting a trained PyTorch model into a Simulink model whose Embedded Coder output is
**library-free generic C** — deployable to a real-time target. The governing principle:

> **"It imports" is not "it deploys."** A network can reproduce PyTorch to ~1e-6 and still fail
> code generation. Treat import fidelity and deployability as **two separate gates**.

Full methodology is in this repository's `docs/`. This file is the decision procedure.

## The procedure

Work through these steps. Never skip a gate.

1. **Understand the model.** Identify the architecture family, the input contract
   (`[batch, window, features]`, sequence-to-sequence, take the last step is the common case),
   and the dataset scaler (input z-score + output de-normalization). If the user has a rich
   checkpoint, read `params.arch`; otherwise inspect the `nn.Module`.

2. **Produce the export contract** (Stage 1, Python). Create three artifacts:
   `<name>_traced.pt`, `<name>.onnx` (opset 17, **fixed batch = 1**, `dynamo=False`), and
   `<name>_ref.mat` (a fixed reference input + the model's output). Use `python/export.py` if the
   model is one of the repo's families; otherwise adapt `scripts/export_template.py` to the
   user's `nn.Module`. Keep the three outputs identical in shape/format.

3. **Import by validation** (Stage 2, MATLAB). Run `matlab/import_network_auto.m`. It tries
   `importNetworkFromPyTorch` then `importNetworkFromONNX`, and **accepts a route only if it
   reproduces the reference within tolerance**. Do not hardcode a route — let the gate choose.
   Note the returned `inputFmt` (`'UUU'` or `'CBT'`).

4. **Gate #1 — import fidelity.** Confirm `max|imported − reference| < 1e-4` (typically
   ~1e-6). If both routes miss, the model needs an upstream change or a custom-layer rebuild;
   see `references/rebuild-templates.md`.

5. **Deployability check.** Run `matlab/codegen_check.m` on the saved net. It generates C with
   `DLTargetLibrary='none'` and scans for third-party DL-library includes.
   - **Clean C, 0 external includes** → the net is embeddable; go to step 7.
   - **Codegen fails / external includes appear** → the import carries a codegen-hostile
     construct (ATEN/custom layer, `HasStateInputs=true`, custom encoder). Go to step 6.

6. **Rebuild from built-in layers** (per-family, written once). Pick the pattern from
   `references/rebuild-templates.md`:
   - conv-family (TCN, CNN) → `convolution1dLayer` (causal padding) + BN + ReLU + Addition +
     `sequenceInputLayer`; template `matlab/rebuild_templates/rebuild_tcn_native.m`.
   - GRU-family → `gruLayer(...,'HasStateInputs',false)`.
   - attention → `selfAttentionLayer` + layerNorm + FC, or an upstream model change.
   Transfer weights from the faithful import, then **re-run gates #1 and the codegen check**.
   Also confirm the rebuilt net **reloads in a fresh MATLAB session** (import-route nets often
   don't — a deployability signal in itself).

7. **Assemble the deployable Simulink model.** scaler → rolling window → **Predict**
   (feedforward) or **Stateful Predict** (recurrent) → take last step → de-normalize.
   Fixed-step discrete solver, `single` precision. See `docs/04_simulink_integration.md`. If
   MathWorks' Simulink agent tooling is available, use it to build the model; otherwise follow
   the block list in `nn2simulink.m`'s `local_build_harness`.

8. **Generate and verify code.** Embedded Coder, `SystemTargetFile='ert.tlc'`,
   `DLTargetLibrary='None'`, `single`. Re-confirm zero external includes. This is the stop line
   — real-time product integration (ConfigurationDesk etc.) is out of scope
   (`docs/06_realtime_outlook.md`).

## Rules

- **Verify, don't trust.** Every claim ("it imports", "it deploys") must be backed by a numeric
  gate you actually ran. Report the numbers.
- **Two gates, always separate.** If something breaks, first decide whether it failed *import
  fidelity* (import problem) or *codegen/fresh-reload* (deployability problem). The fix differs.
- **Prefer the export contract boundary.** You own the `nn.Module` rebuild in Python; the MATLAB
  side only ever consumes the three contract files. Don't push model-specific logic into MATLAB.
- **`dynamo=False`** for ONNX export; **`DLTargetLibrary='none'`** for codegen; **`single`**
  throughout. These three defaults prevent the most common failures.

## Requirements

MATLAB R2025b Update 5+ with Deep Learning Toolbox and the free converter support packages
(PyTorch + ONNX), MATLAB/Embedded Coder + "MATLAB Coder Interface for Deep Learning Libraries",
a C compiler, and a Python env with `torch`/`onnx`/`scipy`. See `docs/` and the repo README.

## References

- `references/failure-signatures.md` — error → cause → fix catalogue.
- `references/version-matrix.md` — importer capabilities per MATLAB release (and one flagged discrepancy).
- `references/rebuild-templates.md` — the three per-family rebuild recipes.

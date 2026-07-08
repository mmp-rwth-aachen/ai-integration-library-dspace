# Simulink integration

Once you have a codegen-ready `dlnetwork`, the deployable model is a small, fixed structure.
The same skeleton serves every family; only the inference block and the windowing differ
between feedforward and recurrent nets.

## The deployable structure

```
 raw inputs ──► [z-score with the dataset scaler] ──► [rolling window] ──► [Predict / Stateful Predict] ──► [take last step] ──► [de-normalize] ──► output
```

- **Scaling.** The deployed network expects **normalized** inputs. Z-score the raw physical
  inputs with the dataset scaler (`(x − mean) / scale`) *inside* the Simulink model, and
  de-normalize the output (`y·scale + mean`). Ship the scaler constants with the model — they
  are part of the deployed artifact. (This repository defaults the scaler to identity; supply
  your dataset's constants via `nn2simulink`'s `'Scaler'` option.)
- **Solver.** Fixed-step **discrete**, one step per real-time tick (e.g. `1e-3` for 1 kHz).
- **Precision.** `single` (float32) throughout. The DL-Toolbox codegen path is float only;
  a real-time x86 FPU handles it natively.

## Feedforward vs. recurrent

| | Feedforward (TCN, cnn1d, transformer) | Recurrent (GRU, cnn_gru) |
|---|---|---|
| Block | **Predict** (stateless) | **Stateful Predict** (holds hidden state) |
| Input | an explicit rolling **`W×NF`** window, take the last of `W` outputs | **one `NF`-vector per step**; the block accumulates state internally |
| Framing | build the window buffer in the model | Rate Transition for framing; no explicit window buffer |
| Format | `[W NF]` fed as `TCB`/`CT` | one channel-vector per tick |

For feedforward nets the rolling window is a buffer that shifts by one row each tick and
appends the newest input; the network sees the whole window and you keep the **last** of its
`W` outputs. For recurrent nets you do **not** buffer a window — you feed one sample per tick
and let the block carry state, which is both simpler and cheaper on the target.

## Two Simulink models, two purposes

1. **Host-simulation harness** — what `nn2simulink.m` builds by default. It uses an
   **Interpreted MATLAB Function** so `predict` runs in the MATLAB interpreter. This is for
   **desktop validation only** — it does *not* generate code. It is the fastest way to confirm
   the converted net reproduces expected behaviour end-to-end in Simulink.
2. **Deployable model** — swap the Interpreted block for a **Predict / Stateful Predict** block
   pointing at the codegen-ready net, add the scaler and window, and set the discrete solver.
   This is the model Embedded Coder turns into C (`05_codegen.md`).

> Do not co-execute in the production model. The "PyTorch Model Predict" and "ONNX Model
> Predict" blocks call out to Python/ONNX-Runtime and **do not generate deployable code** —
> they are desktop-simulation conveniences only.

## Building the model programmatically

`nn2simulink.m`'s `local_build_harness` shows the pattern (blocks, lines, solver settings,
`arrangeSystem`, `save_system`). If you have MathWorks' Simulink agent tooling installed, an
agent can assemble the deployable model for you; otherwise the manual block list in that
function is the recipe to follow. See `05_codegen.md` for the codegen configuration that must
then be set on the model.

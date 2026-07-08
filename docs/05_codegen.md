# Code generation — library-free, generic C

The deployment target has no deep-learning runtime (no cuDNN, oneDNN/MKL-DNN, ARM Compute, or
BLAS). So the network must generate **plain, self-contained C with the weights compiled into
the binary**. The switch that does this is `DLTargetLibrary = 'none'`.

## MATLAB Coder path (function → C)

For an entry function that loads the net and runs one `predict`:

```matlab
cfg = coder.config('lib');
cfg.TargetLang = 'C';
cfg.DeepLearningConfig = coder.DeepLearningConfig('TargetLibrary','none');
codegen -config cfg  cg_step_mynet  -args {coder.typeof(single(0),[NF 1 W])}
```

This is exactly what `matlab/codegen_check.m` automates: it writes the entry function, runs
codegen with `TargetLibrary='none'`, then **scans the generated sources** and asserts that no
third-party DL-library `#include` appears. Zero such includes = the network is embeddable as
generic C.

```matlab
R = nn2simulink('examples/checkpoints/gru_synthetic.pt');
C = codegen_check(R.netFile);
disp(C.message)          % "OK: library-free C generated (... 0 external DL-lib includes)."
```

## Embedded Coder path (Simulink model → C)

On the deployable model (`04_simulink_integration.md`):

```matlab
set_param(mdl,'SystemTargetFile','ert.tlc');   % Embedded Coder
set_param(mdl,'DLTargetLibrary','None');        % library-free
set_param(mdl,'DefaultUnderlyingDataType','single');
slbuild(mdl);
```

The result is generic C with the weights baked in — no external weight files, no runtime
library. (`CODER_DATA_PATH` / external weight files apply only to the mkldnn/cudnn/arm-compute
paths and are not used here.)

## Required support package

`TargetLibrary='none'` still requires the free support package **"MATLAB Coder Interface for
Deep Learning Libraries"** — install it even though you are not linking any library. You also
need a configured C compiler (`mex -setup C`). The verified toolchain for this repository is
MATLAB **R2025b Update 5** with **MinGW-w64**.

## What "verified clean" looks like

For the reference TCN on the proven toolchain: codegen produced ~130 KB of C with the weights
baked in, **0 external-library includes**, and a runtime numeric match to the MATLAB network of
~1e-6. `codegen_check.m` reproduces the include-scan portion of that check automatically; run
it on every net before declaring it deployable.

## Precision and sizing notes

- **float32 only** on this path — no fixed-point. A real-time x86 FPU handles `single` directly.
- Weights compile **into** the binary; at the small model sizes here (a few thousand to ~70k
  parameters) the C is compact.
- Recurrent nets generate a stateful step; confirm the state is carried between calls on the
  target (a Stateful Predict block plus a fixed step handles this).

# Real-time deployment — outlook (out of scope)

This publication stops at **verified library-free C** (`05_codegen.md`). Binding that C into a
specific real-time product is vendor-specific and is deliberately **not** part of this
repository. This page sketches the continuation so the boundary is clear and the last mile is
not a surprise.

## Where the generic C goes next

Because the generated code is plain, self-contained C with the weights compiled in and **no
external library dependencies**, it drops into essentially any embedded real-time build:

- **dSPACE SCALEXIO** — import the Simulink model into ConfigurationDesk, build a real-time
  application, download it, and monitor signals in ControlDesk. The build uses the vendor's own
  system target; the model being library-free is what makes this a clean recompile.
- **Speedgoat / Simulink Real-Time** — build against the `slrealtime` target.
- **Generic RTOS / bare-metal** — compile the C with the target's cross-compiler and call the
  step function from the scheduler.

## Things that bite in the last mile (target-agnostic)

- **Toolchain/version alignment.** The real-time vendor release must support your MATLAB
  release. Mismatches here, not the network, are the usual source of grief.
- **Bit-width and RTOS.** Newer real-time platforms are 64-bit; a build configured for an older
  32-bit target must be re-pointed. This is a build-configuration change, not a model change.
- **Sample rate and state.** Fix the discrete step to the real-time tick; for recurrent nets
  confirm the hidden state persists across steps on the target.
- **Input sourcing on target.** Decide where the live inputs come from (real sensors vs. a
  replay block vs. host injection). The network is agnostic; the surrounding model is not.
- **Carry the source, not just the binary.** Keep the reproducible source (model + net `.mat` +
  build project) so you can rebuild and re-point on the actual target hardware.

## Why this is a safe boundary to publish at

The generic-C artifact is the portable, vendor-neutral unit. Everything above the C is a
product integration that (a) differs per lab and per rig, and (b) may carry site-specific or
partner-specific detail that should not be in a public methodology. Ending at verified
library-free C gives a complete, reproducible story without entangling any particular
real-time product or proprietary bench configuration.

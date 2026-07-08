# Examples — five families, zero proprietary data

These examples exercise the full pipeline on **synthetic, random-weight** versions of the five
reference architectures. They contain **no trained weights and no dataset** — see
`../results/validation_results.md` for the accuracy numbers from the real trained models.

Because import faithfulness and code-generation behaviour depend on a network's **structure**,
not its trained weights, the synthetic examples reproduce the import-fidelity gate (~1e-6) and
every codegen outcome exactly as the trained models do. Only the *accuracy-vs-measured* gate is
meaningless here (there is nothing trained to be accurate about).

## What ships

- `checkpoints/*_synthetic.pt` — one rich checkpoint per family (random weights, committed;
  regenerable with `make_synthetic_examples.py`).
- `exported/` — the export-contract artifacts (traced.pt / onnx / ref.mat); **regenerable**, not
  committed. Produce them with the commands below.

## Run it

**1. (Optional) regenerate the synthetic checkpoints** — deterministic:
```bash
python ../python/make_synthetic_examples.py
```

**2. Stage 1 — produce the export contract** (Python, needs `../python/requirements.txt`):
```bash
python ../python/export.py --ckpt checkpoints/tcn_synthetic.pt --out exported --name tcn
```

**3. Stage 2 — import (auto-routed), generate harness, check deployability** (MATLAB):
```matlab
addpath('../matlab');
setenv('PYTORCH2SIMULINK_PYEXE','<path-to-python-with-torch>');   % or pass 'PyExe',...
R = nn2simulink('checkpoints/tcn_synthetic.pt', 'OutDir','exported');
disp(R.route); disp(R.fidelity);        % expect 'pytorch' / ~1e-6
C = codegen_check(R.netFile);           % expect: raw import FAILS (ATEN) -> motivates rebuild
disp(C.message)
```

## Expected behaviour per family (structure-determined, weight-independent)

| Family | Synthetic params | Import route | Deployable as imported? | Path to deployable |
|---|---|---|---|---|
| `tcn` | 6,241 | PyTorch (`'UUU'`) | **No** — ATEN custom layers, no input layer | conv-family rebuild → **proven clean C** |
| `legacy_cnn` (cnn1d) | 69,796 | PyTorch (`'UUU'`) | No — same ATEN pattern | conv-family rebuild (mechanical) |
| `gru` | 3,777 | ONNX (`'CBT'`) | No — `HasStateInputs=true` | GRU-family rebuild (config + weight copy) |
| `cnn_gru` | 16,417 | ONNX (`'CBT'`) | No — same + conv front-end | GRU-family rebuild + conv |
| `tiny_transformer` | 9,409 | ONNX (`'UUU'`, batch 1) | No — custom encoder layer | attention rebuild / upstream change (open) |

> The "No" column is the whole point: all five **import faithfully** yet none is deployable as
> imported. `codegen_check.m` demonstrates this directly, and the rebuild templates
> (`../matlab/rebuild_templates/`, `docs/03_deployability.md`) close the gap.

## Note on the MATLAB side

The MATLAB stage requires a licensed MATLAB (R2025b Update 5+) with the toolboxes listed in the
top-level README, so it is not run in this repository's automated checks. The Python stage
(Stage 1) is fully runnable from `python/requirements.txt` alone and is what the CI smoke test
covers.

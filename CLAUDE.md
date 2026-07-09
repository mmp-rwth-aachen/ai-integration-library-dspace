# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository Overview

**Project**: AI Integration Library for dSpace — reliable conversion of trained AI models into
Simulink models that generate library-free, embeddable C for real-time targets (dSPACE SCALEXIO,
Speedgoat, bare-metal).

**Part 1 (this release, `pytorch2simulink`)**: PyTorch → Simulink → library-free C. It selects
the MATLAB import route (`importNetworkFromPyTorch` vs `importNetworkFromONNX`) by numerical
validation against a reference output, and supplies per-family rebuild templates for networks
that import faithfully but cannot code-generate. See `docs/00_overview.md`.

**Governing principle:** *"It imports" is not "it deploys."* Import fidelity and deployability
are two separate gates — keep them separate when diagnosing.

## Key Documentation

- `docs/` — the methodology (start with `00_overview.md`); `troubleshooting.md` is the
  failure-signature catalogue.
- `results/validation_results.md` — validation numbers from the trained models.
- `docs/Flyer MMP_dSPACE_Korea_Conference_2026_A4.pdf` — conference presentation materials.

## Development Setup

- **Python side (Stage 1)**: Python 3.12 with `torch` 2.12 (CPU), `onnx` 1.21, `scipy` 1.17 —
  see `python/requirements.txt`. Fully runnable without MATLAB.
- **MATLAB side (Stage 2)**: MATLAB **R2025b Update 5+**, Deep Learning Toolbox + the free
  PyTorch & ONNX converter support packages, MATLAB/Embedded Coder + "MATLAB Coder Interface for
  Deep Learning Libraries", a C compiler (MinGW-w64 verified).

## Project Structure

- `docs/` — methodology + presentation materials
- `python/` — export-contract producer (`export.py`), reference model classes (`models.py`),
  synthetic-example generator (`make_synthetic_examples.py`)
- `matlab/` — validation-driven importer (`import_network_auto.m`), orchestrator
  (`nn2simulink.m`), deployability gate (`codegen_check.m`), `rebuild_templates/`
- `examples/` — data-free synthetic case studies for all five families
- `results/` — validation numbers
- `skill/pytorch-to-simulink/` — a Claude Code skill that drives the procedure
- `tests/` — Stage-1 smoke test

## Architecture & Design

Two-half pipeline joined by a neutral **export contract** (`docs/01_export_contract.md`):
`.pt → traced.pt/onnx/ref.mat` (Python) → import auto-routed by validation → rebuild if
codegen-hostile → Simulink model → Embedded Coder `DLTargetLibrary='none'` → library-free C.
Scope ends at verified generic C; real-time product integration is out of scope
(`docs/06_realtime_outlook.md`).

## Development Workflow

- Stage-1 smoke test: `python tests/smoke_test.py` (also runs in CI, `.github/workflows/ci.yml`).
- Data policy: **no proprietary checkpoints or measured data** in the repo — examples use
  synthetic random-weight networks. Keep it that way.
- Releases are archived to Zenodo (see `.zenodo.json`, `CITATION.cff`); tag `vX.Y.Z` and create
  a GitHub release.

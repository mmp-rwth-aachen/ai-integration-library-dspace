# Changelog

All notable changes to this project are documented here. Versions follow
[Semantic Versioning](https://semver.org/). DOIs are minted per release via Zenodo.

## [1.0.0] — 2026-07 (initial public release)

### Added
- **Methodology** (`docs/`): the representation chain, the export contract, validation-driven
  import routing, the "imports ≠ deploys" deployability argument, Simulink integration,
  library-free code generation, a real-time outlook, and a failure-signature catalogue.
- **Python tooling** (`python/`): five reference architecture families (`models.py`), the
  export-contract producer (`export.py`), and a synthetic-example generator
  (`make_synthetic_examples.py`).
- **MATLAB tooling** (`matlab/`): the validation-driven importer (`import_network_auto.m`), the
  orchestrator (`nn2simulink.m`), the deployability gate (`codegen_check.m`), and a conv-family
  rebuild template (`rebuild_templates/rebuild_tcn_native.m`).
- **Examples** (`examples/`): five data-free synthetic case studies covering both import routes
  and every code-generation outcome.
- **Results** (`results/`): import fidelity, accuracy-vs-measured, and deployability status for
  the five trained families (numbers only; data not distributed).
- **Claude Code skill** (`skill/pytorch-to-simulink/`) plus a plugin marketplace manifest, with
  references for failure signatures, the per-release importer matrix, and the rebuild templates.
- Packaging for a Zenodo software release: `LICENSE` (MIT), `CITATION.cff`, `.zenodo.json`.

### Notes
- Verified toolchain: MATLAB R2025b Update 5, PyTorch/ONNX converters 25.2.2 / 25.2.8,
  MATLAB/Embedded Coder 25.2, MinGW-w64; Python 3.12, torch 2.12.0 (CPU), onnx 1.21.0.
- Before publishing: add co-authors and ORCID(s) to `CITATION.cff` / `.zenodo.json`, and confirm
  the repository URL.

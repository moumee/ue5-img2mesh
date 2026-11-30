# Source and license preservation

This integration freeze copies runtime modules from `Exmesh_Stage2_REFACTOR`.
The local reorganization history was:
`refactoring_pbr_stabilization` → `REFACTOR` → `Exmesh_Stage2_REFACTOR`.
The EXP06 T1 execution used the `reproduction` renderer/objective/training helpers,
not the older `run_step5.py` experiment entry point.

Upstream project reference: [ExMesh](https://github.com/moumee/ExMesh).
The upstream Apache-2.0 license, including the copyright notice
“Copyright (C) 2024, University of Liege, KAUST and University of Oxford”,
is preserved verbatim in `LICENSE`. The immediate local Stage-II source did not
contain a separate license declaration. Preserving this upstream license does not
assert that every local research addition was separately licensed by its authors;
obtain the contributors' terms before any broader redistribution that needs them.
No local author names or rights have been invented or replaced.
Dependencies are installed separately and retain their respective upstream licenses;
their code and datasets are not vendored here.

`provenance/source_sha256.json` records the original bytes of every copied module.
`provenance/t1_harness.sha256` and `t1_configuration.sha256` identify the historical
EXP06/regularization harness and seed-20261110/T1 configuration without publishing
the original machine-specific paths or experiment artifacts.

Integration changes (2026-11-29):

- `reproduction/objective.py`: embed the harness's `(0.2-0.1)*environment_tv`
  correction in the actual optimization objective. Other terms and schedules remain unchanged.
- `reproduction/run.py`: remove the experiment CLI and unused checkpoint loader/imports;
  add an optional progress callback after completed updates. Training/evaluation math remains unchanged.
- New `run.py`, `production.py`, and `input_contract.py`: fixed CLI, validation,
  applied configuration, process status, portable linear environment export.
- Add packaging, documentation, and verification scripts. Retained helper modules
  are copied intact, including their historical branches. Those branches are not exposed
  by the production entry point; no Open3D visibility backend is instantiated in Direct mode.

No Stage-I model weights, datasets, HDRI assets, historical images, experiment
outputs, checkpoints, caches, or virtual environments are distributed.

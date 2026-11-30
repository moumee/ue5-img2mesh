# Freeze validation — 2026-11-29

## Completed

- Python AST syntax parsing and runtime imports of the entry point and all runtime dependencies.
- Five focused tests passed with Python 3.11.16 / PyTorch 2.8.0+cu128 / CUDA 12.8 /
  nvdiffrast 0.4.0 / RTX 5080. NumPy 2.4.6 and Pillow 12.3.0 match requirements.
- `python run.py --help`: exit 0; production CLI exposes only input/output/help.
  Hyperparameter CLI misuse: exit 2.
- Missing input: exit 1, failed `result.json`, applied `configuration.json`, failed progress.
  Existing output: exit 2 and existing result bytes preserved.
- Success entry-point serialization, exit 0, completed progress and result contract checked
  using a stub backend; actual rendering/export checked separately below.
- All requested production preset values checked, including independent 1000 iterations /
  10000 chroma horizon and 0.2 environment TV.
- Actual CUDA objective and environment gradients match independently reconstructed historical
  T1 harness at zero-based steps 0 and 999. Nonzero extra 0.1 TV gradient verified.
  The training helper imports this exact loss function.
- Actual external input contract checked: 10,751 geometry vertices, 20,802 triangles,
  15,207 UV vertices, 49 RGBA views, one PINHOLE camera. No input copied into this repository.
- Minimal CUDA smoke passed: real 49-view preparation, original 45/4 selection,
  **two updates**, 24-pixel patches, 32 training SPP, reduced 96×128 images,
  32² material maps, 8×16 environment, 16 evaluation SPP on four held-out views.
  Actual Adam LRs, finite map/checkpoint tensors, absence of optimized normals,
  PNG dimensions, float32 linear environment `.npy` shape and exact equality to `.pt` checked.
  Smoke artifacts were temporary and removed automatically. This smoke is not the production preset.
- All 17 copied source hashes match the historical T1 configuration and the untouched source.
  Fifteen modules remain byte-identical. The two modified runtime files are documented in NOTICE.md.
- Distribution source scan found no machine-specific absolute paths, credentials/API key values,
  private email addresses, datasets, HDRIs, historical images, runs or checkpoints.
  Git commit author uses the configured GitHub noreply identity.
- Independent Git repository, initial commit and annotated `v1.0.0` tag prepared.

## Not performed / unavailable

- Full 1000-update production training and full-resolution 512-SPP evaluation were intentionally
  not run. No new research, parameter search or extra optimization was performed.
- Fresh environment installation on another PC/OS/GPU was not performed. Installation commands
  were checked against official PyTorch/nvdiffrast documentation and installed package metadata;
  the exact nvdiffrast source commit is pinned.
- Unreal Plugin/Fable execution and Unreal texture import were not performed; plugin implementation
  is outside this freeze. Scene-specific Unreal axis/scale mapping remains the integrator's responsibility.
- GitHub authentication check failed: the CLI reported a token error and outbound API access
  was blocked by the current environment. No remote repository was created and nothing was pushed.
  Private creation/push commands are in README.md.
- Immediate local research additions have no separate license declaration in the source tree.
  Upstream license and provenance were preserved; see NOTICE.md for the precise scope.

Reproduce focused checks with `python -B tests/verify_freeze.py`.
Add `--smoke-input INPUT_DIRECTORY` only for the explicitly reduced two-update smoke.

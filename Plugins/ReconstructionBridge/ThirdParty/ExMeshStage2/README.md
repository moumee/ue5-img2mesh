# ExMesh Stage-II Integration — v1.0.0

캡스톤 Unreal Plugin/Fable 통합용 독립 Python backend다. Stage-I와 Wild
Simplification에서 만든 고정 mesh/UV/초기 RGB texture를 받아 Albedo, Roughness,
Environment를 최적화한다. 연구 실행기 및 Unreal Plugin 구현은 포함하지 않는다.
기존 `Exmesh_Stage2_REFACTOR`의 EXP06 T1을 동결했다. 렌더링과 최적화 구현을 재사용한다.

## 환경과 설치

확인한 실행 환경: Windows, Python **3.11.16**, PyTorch **2.8.0+cu128**,
CUDA **12.8**, nvdiffrast **0.4.0** (requirements의 commit), NumPy **2.4.6**,
Pillow **12.3.0**, NVIDIA RTX 5080. NVIDIA GPU가 필수이며 CPU 실행은 지원하지 않는다.
GPU 메모리 요구량은 mesh와 입력 이미지에 따라 다르다. 새 PC에서의 설치는 별도 확인이 필요하다.

Python 3.11, Git, NVIDIA driver, CUDA Toolkit 12.8, C++ compiler를 먼저 설치한다.
Windows는 Visual Studio Build Tools의 **Desktop development with C++**와 Windows SDK를
설치하고 x64 Native Tools/Developer PowerShell에서 실행한다. `nvcc`와 `cl`을 찾을 수 있어야 한다.
CUDA Toolkit은 설치할 PyTorch CUDA 버전과 맞춘다.
설치 근거: [nvdiffrast 공식 문서](https://nvlabs.github.io/nvdiffrast/),
[PyTorch 버전별 설치](https://pytorch.org/get-started/previous-versions/).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install setuptools wheel ninja
python -m pip install --no-build-isolation -r requirements.txt
python -c "import torch, nvdiffrast.torch; print(torch.__version__, torch.cuda.is_available())"
```

마지막 출력의 CUDA 사용 가능 여부가 `True`여야 한다. nvdiffrast는 C++/CUDA extension을
빌드하며 최초 렌더링 때도 빌드가 발생할 수 있다. requirements는 Python 패키지만 설치한다.
Direct 경로에는 Open3D, PyTorch3D, Stage-I 모델, COLMAP 실행 파일이 필요하지 않다.
다른 OS/GPU는 검증하지 않았다.

## 실행

저장소 루트에서 실행한다. 상대 경로는 현재 작업 디렉터리 기준이다.
출력 디렉터리는 아직 존재하지 않아야 하고 입력 디렉터리와 트리가 분리되어야 한다.

```powershell
python run.py --input INPUT_DIRECTORY --output OUTPUT_DIRECTORY
python run.py --help
# 실제 경로 예시 (데이터는 저장소에 포함되지 않음)
python run.py --input ../prepared_asset --output ../stage2_result_001
```

`--input`, `--output` 외의 학습 옵션은 제공하지 않는다. 기존 출력에는 덮어쓰지 않는다.
입력 mesh, UV, camera, 초기 texture는 수정하지 않는다.

## 고정 Production Parameter

실제 설정은 `production.py`에 있고 매 실행 `configuration.json`으로 저장된다.

| 항목 | 고정값 |
|---|---|
| Mode / iteration | Direct / 1000 |
| Training / evaluation SPP | 32 / 512 |
| Patch / material resolution | 24×24 / 2048×2048 |
| Environment width × height | 512×256 |
| Material / environment LR | 0.00125 / 0.0075, constant |
| Material / environment TV | 0.1 / **0.2** |
| Initial chroma / decay horizon | 0.1 / **10000** |
| Initial roughness / environment | 0.5 / 0.5 (linear) |
| Metallic / seed | 0 / 20261110 |
| Normal optimization / visibility / indirect | False / False / False |
| Prepared image height × width | 768×1024 |
| Training / held-out views | 45 / 4, camera direction farthest-point selection |
| Evaluation | 4 held-out views only |

Loss = masked log1p L1 + 0.2 D-SSIM(sRGB) + 0.1 projected material TV
+ 0.2 environment atlas TV + chroma weight × squared global mean RGB deviation.
Chroma weight at zero-based step `s` is `0.1 * max(1-s/9999, 0)`.
1000 updates use `s=0..999`; the final weight is about 0.090009, not zero.
Adam uses betas=(0.9,0.999), eps=1e-8, no weight decay. Albedo is initialized by
sRGB-to-linear conversion then area resizing; roughness is clamped to [0.08,1],
albedo to [0,1], environment to nonnegative HDR after each update.
Projected material TV sums Albedo and Roughness terms. Environment sampling uses
solid angle importance with a 1% uniform mixture; view/crop and lighting generators
and evaluation seeds remain those of T1. CUDA reductions can be nondeterministic.

T1's historical harness added `(0.2-0.1)*environment_tv` to the original objective.
`reproduction/objective.py` now performs that correction directly in the Loss used
by `training()`; configuration metadata alone does not change the coefficient.
The gradient/equation check is in `tests/verify_freeze.py`.

## Input / Output 예시

```text
INPUT_DIRECTORY/
  xatlas_version.obj             # simplified triangles, positive v/vt indices
  xatlas_version_texture.png     # initial sRGB RGB texture
  sparse/0/cameras.txt           # COLMAP undistorted PINHOLE text
  sparse/0/images.txt            # pose + POINTS2D line pairs
  images/0000.png                # sRGB RGBA; alpha is the mask
  images/...                    # at least 49 distinct views
```

UV atlas는 OBJ의 `vt`와 face의 독립 UV indices로 전달한다. 별도 UV 이미지나
mask 폴더는 읽지 않는다. PNG alpha > 0.5가 foreground이며 RGB 파일을 단순히
RGBA로 변환해 불투명 alpha를 붙이는 것은 올바른 segmentation을 대체하지 않는다.
세부 camera/coordinate 규격과 제약은 [INTEGRATION.md](INTEGRATION.md)를 따른다.

```text
OUTPUT_DIRECTORY/
  albedo.png                    # 2048² sRGB, Unreal sRGB ON
  roughness.png                 # 2048² linear scalar replicated to RGB, sRGB OFF
  environment_linear.npy        # [256,512,3] float32, linear HDR, authoritative
  environment.png               # clipped sRGB preview
  albedo_linear.pt, roughness_linear.pt, environment_linear.pt
  configuration.json            # applied preset, selected views, runtime, hashes
  result.json                   # success/failed, elapsed seconds, artifact paths
  progress.json                 # atomic polling state
  metrics.json, history.csv, loss_curves.png, uv_coverage.pt
  checkpoint.pt, checkpoint_0500.pt, checkpoint_1000.pt
  held_out/<image stem>/...      # reference/render components and tensors
```

Normal map은 복원하지 않는다. 원본 mesh/UV를 그대로 재사용하며 Metallic=0,
Environment는 material에 bake하지 않는다. Environment PNG는 HDR 조명으로 사용하지 않는다.
실패 시 일부 파일이 존재할 수 있다. exit code와 result status가 모두 성공일 때만 import한다.

## 검증과 공유

```powershell
python -B tests/verify_freeze.py
# 선택: 실제 외부 입력을 이용한 2-update 저해상도 CUDA smoke (production 실행 아님)
python -B tests/verify_freeze.py --smoke-input INPUT_DIRECTORY
```

검증 범위는 [VALIDATION.md](VALIDATION.md), 출처와 변경 기록은 [NOTICE.md](NOTICE.md)를 참고한다.
전체 1000-update 재학습이나 parameter 탐색은 freeze 검증에 포함하지 않았다.

GitHub CLI 인증을 확인한 후 private 저장소로 업로드한다. 아래 명령은 사용자가 실행한다.

```powershell
gh auth login --hostname github.com
gh auth status
gh repo create ExMesh-Stage2-Integration --private --source=. --remote=origin
git push -u origin main
git push origin v1.0.0
gh repo view --web
```

Private repository의 Settings → Collaborators에서 팀원을 초대하고 링크와 `v1.0.0`을 전달한다.
Dataset/HDRI/images/checkpoints/runs/cache/venv는 포함하지 않는다.

# Fable / Unreal integration contract — v1

## Plugin 책임과 호출

Stage-II는 이미 구현된 독립 backend다. Plugin은 Stage-I 및 Wild Simplification의
mesh/UV/texture와 원래 multi-view/camera/mask를 준비하고, 별도 Python process를 실행하고,
진행률을 표시하고, 성공 결과를 import한다. Renderer/Optimizer를 재작성하지 않는다.
Unreal 내장 Python 환경에 torch를 설치하는 대신 전용 Python 3.11 CUDA 환경을 사용한다.

Plugin 설정에서 backend root와 Python executable을 선택하게 한다. executable과 인수를
분리해 process를 실행하고 공백이 있는 경로를 각각 quote한다. UI thread를 차단하지 않는다.
Python subprocess로 표현한 동일한 호출 규격:

```python
process = subprocess.Popen(
    [python_executable, "-u", str(backend_root / "run.py"),
     "--input", str(input_directory), "--output", str(new_output_directory)],
    cwd=backend_root, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    text=True, encoding="utf-8", errors="replace",
)
# Read stdout and stderr concurrently; waiting without draining pipes can deadlock.
```

상대 경로 해석은 process cwd 기준이다. Plugin에서는 절대 경로 전달을 권장한다.
사용자 PC의 경로는 코드에 하드코딩하지 않는다. 각 작업은 고유한 새 output directory를 쓴다.
현재 resume/추가 CLI parameter/자동 재시도는 제공하지 않는다.

## Input Contract

| 파일 | 실제 Loader 규격 |
|---|---|
| `xatlas_version.obj` | 삼각형 OBJ, `v x y z`, `vt u v`, `f v/vt ...` 또는 `v/vt/vn`; 양수 1-based index; UV [0,1] |
| `xatlas_version_texture.png` | 초기 sRGB RGB appearance; linear로 변환한 후 2048² area resize |
| `sparse/0/cameras.txt` | `CAMERA_ID PINHOLE WIDTH HEIGHT fx fy cx cy`; undistorted images |
| `sparse/0/images.txt` | COLMAP text의 pose line + POINTS2D line pair; 아래 참조 |
| `images/<NAME>` | camera 원본 WIDTH×HEIGHT의 실제 RGBA PNG; RGB=sRGB, alpha=mask |

```text
# cameras.txt example
1 PINHOLE 1024 768 900 900 512 384

# images.txt: each pose MUST be followed by a POINTS2D line, even when blank
# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME
1 1 0 0 0 0 0 2 1 0000.png

```

실제 pose는 Stage-I 카메라를 사용한다. 위 숫자는 포맷 예시다.
`points3D.txt`, `.bin`, distortion camera models, MTL, OBJ normals는 읽지 않는다.
별도 mask는 alpha에 합쳐 전달한다. 이미지 이름은 `images/` 내부 상대 경로이며 고유해야 한다.
최소 49개 distinct views가 필요하다. 이름순 첫 view에서 시작해 camera 방향의
farthest-point sampling으로 45 train + 4 held-out을 선택한다. 49보다 많으면 49개만 선택한다.
48개 이하를 자동 보완하지 않는다. 선택된 모든 view에 alpha/raster 공통 foreground가 있어야 한다.
선택 결과는 `configuration.json`의 `train`, `held_out`으로 확인한다.

입력 이미지는 768×1024로 alpha-premultiplied **linear RGB** area resize한다.
그 후 alpha > 0.5와 raster mask의 교집합으로 loss 영역을 정한다. Intrinsics도 원본
camera dimensions에서 해당 크기로 x/y 각각 scale한다. 왜곡 보정/pose 추정은 backend 밖에서 끝내야 한다.

## Camera / Coordinate Convention

COLMAP quaternion 순서는 `(qw,qx,qy,qz)`이고 world-to-camera 변환은
`X_camera = R(q) X_world + t`, camera center는 `-R^T t`다.
Camera axes는 +X right, +Y down, +Z forward이다. Mesh와 camera는 동일한 world frame/scale을 사용한다.
투영 시 y를 반전해 OpenGL clip/framebuffer를 만들며 near=0.1, far=10.0이다.
이 clipping 범위에 맞는 Stage-I 좌표를 제공한다. backend는 scene 정규화나 Unreal 단위 변환을 하지 않는다.

파일 이미지는 위→아래 row order다. Loader는 target을 아래→위 framebuffer로 반전하고,
export render는 다시 반전한다. Texture는 파일 row order를 유지하며 UV sampling 시
`(u,1-v)`와 bilinear/clamp/texel-center convention을 사용한다. Plugin에서 추가 flip하지 않는다.
Mesh의 geometry index와 UV index는 독립적으로 보존한다. Geometry/UV는 최적화하지 않는다.
Shading normals는 triangle winding과 공유 geometry vertices의 area-weighted normals에서 계산한다.
OBJ `vn`이나 tangent normal map을 최적화하지 않는다.

Unreal은 왼손 좌표와 cm를 사용하므로 Plugin은 Stage-I export/import에 사용한 동일한
axis/scale 변환을 mesh, camera, environment direction 모두에 일관되게 적용해야 한다.
이 저장소에는 특정 Stage-I↔Unreal 변환 행렬이 정의되어 있지 않다. mesh만 회전/scale하고
camera를 원래 좌표로 두면 잘못된 결과가 된다. 좌표 변환으로 handedness를 바꾸면 winding도 유지한다.

Environment는 world-space lat-long이다. row 0=+Y pole, last row=-Y pole,
`theta=pi*v`, `phi=2*pi*u`, direction=`(sin(theta)*sin(phi), cos(theta), sin(theta)*cos(phi))`.
u=0의 적도는 +Z, u=0.25는 +X다. Scene의 임의 world frame을 유지하므로
Unreal environment importer가 axis와 yaw를 이 규격에 맞춰 변환해야 한다.

## Output / Color Space / Unreal Material

| Artifact | 의미 / Unreal 연결 |
|---|---|
| `albedo.png` | 2048² 8-bit sRGB RGB; **sRGB ON** → Base Color |
| `roughness.png` | 2048² 8-bit linear scalar replicated RGB; **sRGB OFF**, Masks/Grayscale compression → R → Roughness |
| `environment_linear.npy` | float32 [256,512,3], RGB, linear HDR radiance; 환경조명 별도 처리 |
| `environment_linear.pt` | 동일 선형 환경값의 PyTorch tensor; Python용 |
| `environment.png` | sRGB OETF 후 [0,1] clipped preview; HDR lighting 원본으로 사용 금지 |
| `configuration.json` | 적용 preset, source hashes, runtime, split, paths |
| `result.json` | schema_version=1, status, seconds, input/output/configuration, outputs 또는 error |

기존 Stage-I/Wild Simplification mesh와 동일한 UV channel을 사용한다. 새 mesh/UV를 만들거나
texture를 재투영하지 않는다. Metallic은 constant **0**, Specular는 dielectric F0=0.04에
대응하는 Unreal 기본값 0.5를 사용한다. Normal pin은 비워 mesh normals를 사용한다.
Albedo를 Emissive에 연결하거나 Environment를 Base Color에 bake하지 않는다.
Environment `.npy`는 Unreal이 직접 import하는 asset 포맷이 아니다. Plugin의 Python helper에서
선형 HDR texture/cubemap 포맷으로 변환하고 environment lighting/SkyLight 경로에 따로 연결한다.
Material에 baked illumination으로 곱하지 않는다. Backend의 visibility/indirect는 꺼져 있다.
Unreal의 shading/lighting pipeline과 pixel-identical 출력을 보장하지 않는다.

`result.json` success 예시 (경로는 예시):

```json
{
  "schema_version": 1,
  "preset": "EXP06-T1-v1.0.0",
  "status": "success",
  "input": "/jobs/input_asset",
  "output": "/jobs/output_asset",
  "configuration": "/jobs/output_asset/configuration.json",
  "completed_iterations": 1000,
  "seconds": 123.4,
  "outputs": {
    "albedo": "/jobs/output_asset/albedo.png",
    "roughness": "/jobs/output_asset/roughness.png",
    "environment": "/jobs/output_asset/environment_linear.npy",
    "environment_preview": "/jobs/output_asset/environment.png",
    "configuration": "/jobs/output_asset/configuration.json",
    "metrics": "/jobs/output_asset/metrics.json",
    "coverage": "/jobs/output_asset/uv_coverage.pt"
  }
}
```

기타 출력은 README의 tree를 참고한다. 입력 mesh/UV 경로는 원래 input을 계속 사용한다.
Albedo/Roughness의 `.pt`는 quantization 전 선형 tensor이다. `uv_coverage.pt`는 training에서
직접 관측한 atlas texels 표시다. 미관측 영역은 복원 정확성을 보장하지 않는다.

## 진행률과 종료 처리

stdout은 `event=progress`/`event=result` JSON line과 기존 helper의 일반 텍스트 로그를
함께 포함한다. JSON parse가 되는 event line만 읽거나, `progress.json`을 polling한다.
파일은 temporary write + replace로 갱신한다. polling 시 일시적인 read 오류는 다음 poll에서 재시도한다.

stage 순서: validating → preparing → training → evaluating → complete.
training은 25 updates마다 완료 횟수와 training_percent를 기록한다.
초기 extension build/input preparation/evaluation에는 세부 percent가 없다.
training_percent=100이어도 evaluation이 남을 수 있으므로 완료 표시를 하지 않는다.

성공: process exit **0** AND `result.json.status == "success"` AND 필수 outputs 존재를 확인한 뒤 import.
실패: exit **1**, `status="failed"`, `error.type`/`error.message`, stderr traceback.
출력 폴더 생성 실패·기존 폴더·CLI 오용은 exit **2**이며 result.json이 없을 수 있다.
KeyboardInterrupt는 가능한 경우 실패 기록을 남긴다. 강제 kill/OOM/전원 종료는 result 없이
부분 파일만 남길 수 있다. Plugin은 process 종료와 결과 누락을 실패/취소로 처리한다.
결과가 success여도 exit가 nonzero이면 import하지 않는다. 재시도는 새로운 output을 사용한다.
입력 validation은 파일/형식 검사를 제공하며, 실제 pose/mesh 정합성은 raster overlap과 시각 검토가 필요하다.

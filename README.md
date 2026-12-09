# ReconstructionBridge

**Unreal Engine 5.7에서 사진을 3D 메시로 만들고 게임용 LOD로 가져오는 에디터 플러그인입니다.** 여러 시점 사진을 이용한 ExMesh 복원과 사진 한 장을 이용한 Pixal3D 빠른 생성을 지원합니다. 데이터 준비, 실행, 상태 확인, 메시 임포트를 에디터 유틸리티 위젯에서 진행합니다.

> 이 저장소는 `img2mesh.uproject`와 `Plugins/ReconstructionBridge`를 포함한 언리얼 프로젝트입니다. 플러그인의 생성·학습 기능은 에디터에서 사용합니다.
>
> 소프트웨어융합학과 이승환, 김건우
> 디지털콘텐츠학과 이시현

## 주요 기능

| 기능 | 입력 | 처리 결과 |
| --- | --- | --- |
| ExMesh 복원 | 여러 방향에서 촬영한 사진 또는 준비된 데이터셋 | 텍스처가 있는 원본 메시 |
| Auto LOD | ExMesh 학습 결과 | PPQ 기반 중요도 계산 → photometric 단순화 → 외관 정제 → LOD가 포함된 Static Mesh |
| Quick LOD | 사진 한 장 | Pixal3D 생성 → Wild 단순화 → 외관 정제 → LOD가 포함된 Static Mesh |
| Stage-II | 다중 시점 ExMesh 결과 | 지원되는 데이터셋에서 albedo·roughness 재질과 환경 큐브맵 생성 |

사진 폴더나 영상 파일을 ExMesh 입력으로 주면, 필요한 경우 프레임 추출 → COLMAP 카메라 추정 → 마스크 생성 → 초기 메시·깊이 준비를 자동으로 진행합니다. 이미 준비된 데이터셋도 사용할 수 있습니다.

## 시작하기

### 요구 사항

- Windows, Unreal Engine **5.7**, Git
- Miniconda, Anaconda 또는 Miniforge
- NVIDIA RTX GPU 및 해당 GPU에 맞는 최신 드라이버
- 설치 파일과 모델 가중치를 받을 디스크 공간: 전체 자동 설치 시 약 **20–25 GB** 다운로드

기본 설치에서는 `Setup/wheels`에 포함된 CUDA 확장 wheel을 사용하므로 **CUDA Toolkit과 Visual Studio C++ Build Tools를 수동 설치할 필요가 없습니다.** RTX 20–40 시리즈는 cu121, RTX 50 시리즈는 cu128 구성으로 설치 스크립트가 분기합니다. Pixal3D는 CUDA 13을 사용하므로 드라이버 580 이상이 필요합니다. 장치별 세부 조건은 [설치 스크립트](Plugins/ReconstructionBridge/Setup/setup_exmesh_env.bat)를 확인하세요.

### 설치

1. 저장소를 받습니다.

   ```powershell
   git clone --recurse-submodules https://github.com/moumee/ue5-img2mesh.git
   ```

2. `img2mesh.uproject`를 Unreal Engine 5.7로 엽니다.
3. 에디터 시작 시 설치 안내가 뜨면 진행하거나, **Tools > Reconstruction Bridge Setup...**을 선택합니다. 설치가 끝난 뒤 에디터를 다시 시작합니다.
4. **Tools > Reconstruction Bridge** 또는 툴바 버튼으로 위젯을 엽니다.

설치를 다시 실행하거나 특정 구성요소만 설치하려면 `Plugins/ReconstructionBridge/Setup/setup_exmesh_env.bat`를 사용할 수 있습니다. 예: `setup_exmesh_env.bat pixal3d`. 기존 conda 환경은 재사용합니다.

## 사용 방법

### A. 여러 장의 사진으로 정확한 복원

1. 위젯의 **Dataset Path**에 여러 각도에서 촬영한 사진 폴더, 영상 파일 또는 준비된 데이터셋 경로를 입력합니다.
2. **Validate Dataset**으로 입력을 확인합니다. 원본 사진·영상은 이 단계에서 전처리 예정 경로를 안내하며, **Run ExMesh**를 누르면 전처리가 시작됩니다.
3. **Iterations**를 설정하고 **Run ExMesh**를 누릅니다. **Check ExMesh Status**에서 완료 여부를 확인합니다.
4. 결과를 바로 살펴보려면 **ImportLatestMesh**를 사용합니다. 게임용 LOD를 만들려면 **Run Auto LOD**를 누르고 **Check Auto LOD Status**에서 진행 상황을 확인합니다.
5. 완료된 Static Mesh를 콘텐츠 브라우저의 `/Game/ReconstructionBridge/AutoLOD`에서 엽니다. 원본은 LOD0, 단순화·정제 결과는 LOD1 이후에 들어갑니다.

Auto LOD는 선택한 학습 실행의 체크포인트를 사용하며, 원본 OBJ·MTL·PNG가 없으면 먼저 내보냅니다. 카메라 정보가 있는 결과에는 PPQ와 photometric 단순화를 사용합니다. Stage-II를 사용할 수 있는 다중 시점 데이터셋에서는 재질과 환경 큐브맵도 생성할 수 있습니다. 생성된 환경맵을 현재 레벨의 SkyLight에 연결하려면 위젯의 **Apply Stage 2 Sky Light**를 사용합니다.

### B. 사진 한 장으로 빠르게 생성

1. **Pixal3D / Quick LOD** 영역에서 사진 경로와 높이 등을 입력합니다.
2. **Run Quick LOD**를 누르고 상태 버튼에서 `PIXAL3D → SIMPLIFY → REFINE → IMPORT` 진행을 확인합니다.
3. 완료된 Static Mesh를 `/Game/ReconstructionBridge/AutoLOD`에서 확인합니다.

Quick LOD는 Pixal3D와 ComfyUI가 완전히 설치되어 있으면 Pixal3D를 사용합니다. 설치되지 않았고 TripoSR 경로가 설정되어 있으면 TripoSR로 대체합니다. 사진 한 장으로는 보이지 않는 면을 추정하므로 실제 물체의 정밀 복원과는 용도가 다릅니다. **Stage-II는 다중 시점 데이터셋이 필요한 ExMesh 경로에서만 실행됩니다.**

## 설정과 결과 위치

- 플러그인: `Plugins/ReconstructionBridge`
- ExMesh 학습 출력: `<프로젝트>/Saved/ReconstructionBridge/outputs/plugin_run_.../`
- 원본 OBJ·MTL·PNG: 해당 실행 폴더의 `export/`
- LOD v2 설정·작업 결과: `<프로젝트>/Saved/ExMeshLOD/`
- 전처리된 데이터셋: `<프로젝트>/Saved/ReconstructionBridge/datasets/`
- 임포트된 UE 에셋: `/Game/ReconstructionBridge/Generated`, `/Game/ReconstructionBridge/AutoLOD`

외부 환경을 다른 위치에 설치했다면 `Saved/ExMeshLOD/settings.json`의 ExMesh·ComfyUI 경로를 설정할 수 있습니다. Stage-II는 `stage2: "auto" | "on" | "off"`로 제어하며 기본값은 `auto`입니다. `on`은 필요한 데이터 또는 백엔드가 없을 때 오류를 표시합니다.

## 문제 해결

- **설치 안내가 계속 표시됨:** `Tools > Reconstruction Bridge Setup...`을 실행하고 설치 콘솔에 `Setup finished.`가 표시된 뒤 에디터를 재시작하세요.
- **검증은 되지만 ExMesh 실행이 진행되지 않음:** 사진·영상 전처리 중인지 `Saved/ReconstructionBridge/datasets/<데이터셋>/prepare.log`를 확인하세요. 카메라 추정과 마스크 생성에는 시간이 걸릴 수 있습니다.
- **Auto LOD에서 원본 OBJ를 찾지 못함:** 해당 학습 폴더의 `point_cloud/iteration_<N>` 체크포인트를 확인하세요. 최신 코드의 Auto LOD에는 OBJ 내보내기 단계가 포함되어 있습니다.
- **Stage-II 환경맵이 없음:** Quick LOD 결과에는 Stage-II가 적용되지 않습니다. ExMesh 경로라면 준비된 다중 시점 데이터셋에 `sparse/0`이 있고 Stage-II 백엔드가 설치되었는지 확인하세요.
- **진행 상태 확인:** 위젯의 상태 버튼 또는 Unreal **Output Log**를 사용하세요. 에러가 발생하면 해당 실행 폴더의 로그도 확인할 수 있습니다.

## 라이선스

포함된 사전 빌드 wheel의 제3자 고지는 [THIRD_PARTY_NOTICES.md](Plugins/ReconstructionBridge/Setup/wheels/THIRD_PARTY_NOTICES.md)를 확인하세요. ExMesh, COLMAP, ComfyUI 및 모델 가중치의 사용 조건도 각각 확인해야 합니다.

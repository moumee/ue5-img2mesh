# Frozen Stage-II backend

- Stage-II는 이미 구현된 독립 Python backend다. Fable 및 다른 통합 agent는 기존
  Rendering/BRDF/Sampling/Loss/Optimization 코드를 재작성하지 않는다.
- Production Parameter 변경 금지. `production.py`의 EXP06 T1을 그대로 사용한다.
  iterations=1000과 chroma_horizon=10000은 별도 값이다. 실제 environment TV coefficient는 0.2다.
- Plugin은 입력 준비, Python Process 실행, 진행률 표시, 성공 결과 Import만 담당한다.
  Unreal Plugin 자체는 이 저장소의 구현 범위가 아니다.
- Stage-I 및 Wild Simplification 결과의 고정 mesh, UV atlas, initial RGB texture를 이어받는다.
  원래 multi-view images, alpha masks, COLMAP PINHOLE cameras도 함께 전달한다.
- 입력 형식과 좌표·색 공간·실패 처리 규격은 INTEGRATION.md를 따른다.
- 기존 mesh/UV 유지, Metallic=0, Normal Map 복원 없음, Environment material bake 금지.
- production CLI에는 parameter override를 추가하지 않는다. 신규 연구, 전체 재학습,
  hyperparameter 탐색, 추가 최적화를 수행하지 않는다.
- `tests/verify_freeze.py`의 2-update 저해상도 smoke는 검증 전용이며 Production Preset이 아니다.
- 원본 연구 저장소를 수정하거나 삭제하지 않는다. 데이터·출력·checkpoint·cache·환경·비밀값을 commit하지 않는다.
- Renderer/Optimization의 의도적 변경은 provenance와 modified-file notices에 명시되어 있다.
  새로운 배포/공개는 사용자의 명시적 지시를 따른다.

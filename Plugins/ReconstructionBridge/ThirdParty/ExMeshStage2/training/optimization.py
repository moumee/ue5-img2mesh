"""학습: PBR 맵 초기화, 손실 계산, Adam 업데이트와 체크포인트 저장.

읽기 순서는 initialize_pbr_maps → train → loss → backward이며, 렌더링은 별도 모듈이다."""

import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from rendering.environment import srgb_to_linear, linear_to_srgb
from rendering.rasterizer import sample_material, surface_slice
from rendering.rendering import components


def initialize_pbr_maps(rgb_texture, *, texture_size=2048, environment_size=(256, 512), fixed_roughness=False,):
    # 색을 먼저 선형화해야 resize와 이후 조명 곱셈의 의미가 일관된다.
    with torch.no_grad():

        #initial pbr maps
        linear = srgb_to_linear(rgb_texture)
        albedo = F.interpolate(linear.permute(2, 0, 1)[None], (texture_size, texture_size), mode="area",)[0].permute(1, 2, 0).contiguous()
        roughness = albedo.new_full((texture_size, texture_size, 1), .5)
        environment = albedo.new_full((*environment_size, 3), .5)

    # 최적화할 맵만 leaf tensor의 gradient를 활성화한다.
    return dict(
        albedo=albedo.requires_grad_(),
        roughness=roughness.requires_grad_(not fixed_roughness),
        environment=environment.requires_grad_(),
    )


def ssim(prediction, reference, mask):
    """3×3 지역 통계로 SSIM을 계산하고 유효 전경 중심과 RGB 채널에 대해 평균한다."""

    prediction = prediction.permute(2, 0, 1)[None]
    reference = reference.permute(2, 0, 1)[None]

    # SSIM의 밝기/대비/구조 비교에 필요한 지역 평균·분산·공분산.
    mean_prediction = F.avg_pool2d(prediction, 3, 1, 1)
    mean_reference = F.avg_pool2d(reference, 3, 1, 1)
    variance_prediction = (
        F.avg_pool2d(prediction * prediction, 3, 1, 1) - mean_prediction * mean_prediction
    )
    variance_reference = (
        F.avg_pool2d(reference * reference, 3, 1, 1) - mean_reference * mean_reference
    )
    covariance = F.avg_pool2d(prediction * reference, 3, 1, 1) - mean_prediction * mean_reference

    numerator = ((2 * mean_prediction * mean_reference + .01**2) * (2 * covariance + .03**2))
    denominator = (
        (mean_prediction * mean_prediction + mean_reference * mean_reference + .01**2)
        * (variance_prediction + variance_reference + .03**2)
    ).clamp_min(1e-12)
    return (numerator / denominator)[0].permute(1, 2, 0)[mask].mean()


def tv(texture):
    """텍스처의 세로/가로 인접 값 차이의 절댓값 평균을 합한다."""

    return (texture[1:] - texture[:-1]).abs().mean() + (texture[:, 1:] - texture[:, :-1]).abs().mean()


def sampled_tv(texture):
    """기존 4096개 인접 픽셀 쌍을 추출하여 L1 TV를 추정한다.
    
    마지막 행/열을 기준점으로 뽑지 않는 기존 표본 규칙과 난수 소비를 유지한다."""

    rows = torch.randint(texture.shape[0] - 1, (4096,), device=texture.device)
    cols = torch.randint(texture.shape[1] - 1, (4096,), device=texture.device)
    return (
        (texture[rows + 1, cols] - texture[rows, cols]).abs().mean()
        + (texture[rows, cols + 1] - texture[rows, cols]).abs().mean()
    )


def projected_tv(surface, texture, mask):
    """UV 재질을 화면에 투영한 뒤, 양쪽 모두 유효한 이웃 픽셀에만 TV를 적용한다."""

    projected = sample_material(surface, texture)
    vertical = mask[1:] & mask[:-1]
    horizontal = mask[:, 1:] & mask[:, :-1]
    return (
        (projected[1:] - projected[:-1])[vertical].abs().sum()
        / (vertical.sum() * projected.shape[-1]).clamp_min(1)
        + (projected[:, 1:] - projected[:, :-1])[horizontal].abs().sum()
        / (horizontal.sum() * projected.shape[-1]).clamp_min(1)
    )


def loss(prediction, target, mask, surface, maps, step, iterations, *,
         corrected=False, exact_environment_tv=False):
    """영상 재구성 손실과 재질/조명 정규화를 합친다.
    
    log1p L1 + 0.2 D-SSIM + 0.1 TV + 0.1(1-step/iterations) chroma.
    corrected는 기존 교정 실험의 sRGB SSIM/투영 TV/전역 chroma 분기이다."""

    # 1. 영상 손실: log-L1은 선형 RGB, SSIM 입력 공간만 실험에 따라 다르다.
    log_l1 = (torch.log1p(prediction[mask]) - torch.log1p(target[mask])).abs().mean()
    image = log_l1 + .2 * (1 - ssim(
        linear_to_srgb(prediction) if corrected else prediction,
        linear_to_srgb(target) if corrected else target,
        mask,
    )) / 2

    # 2. 기존/교정 실험의 정규화 정의와 난수 소비 순서를 그대로 유지한다.
    albedo, environment, roughness = (maps[k] for k in ("albedo", "environment", "roughness"))
    if corrected:
        # exact-TV라도 표본 TV 난수를 먼저 소비한다. 다음 패치/TV 추출 순서가 달라지면 안 된다.
        environment_tv = sampled_tv(environment)
        if exact_environment_tv:
            environment_tv = tv(environment)
        regularizer = (projected_tv(surface, albedo, mask) + environment_tv
                       + projected_tv(surface, roughness, mask))
        mean = environment.mean((0, 1))
        chroma = (mean - mean.mean()).square().sum()
    else:
        regularizer = sampled_tv(albedo) + sampled_tv(environment) + sampled_tv(roughness)
        chroma = (environment - environment.mean(-1, keepdim=True)).abs().mean()

    # 3. 환경 chroma 제약은 학습 진행에 따라 선형으로 줄인다.
    return image + .1 * regularizer + .1 * (1 - step / iterations) * chroma, log_l1


def patch(target, size=24):
    """유효 전경 픽셀을 중심으로 24×24 패치를 고른다. 기존 경계 clipping을 유지한다."""

    height, width = target["mask"].shape
    coords = target["coords"]
    center = coords[torch.randint(len(coords), (1,), device=coords.device)][0]
    row = int(center[0].clamp(size // 2, height - size // 2)) - size // 2
    col = int(center[1].clamp(size // 2, width - size // 2)) - size // 2
    region = (slice(row, row + size), slice(col, col + size))
    return (surface_slice(target["surface"], target["normal_image"], region),
            target["rgb"][region], target["mask"][region])


def save_checkpoint(path, maps, optimizer, completed, history):
    """맵·Adam 상태·완료 횟수·이력을 저장한다."""

    path = Path(path)
    torch.save(
        dict(
            iterations=completed,
            **{k: v.detach() for k, v in maps.items()},
            optimizer=optimizer.state_dict(),
            history=history,
        ),
        path,
    )


def load_checkpoint(path, *, device="cuda"):
    """평가에 사용할 A/R/E 맵을 체크포인트에서 읽는다."""
    raw = torch.load(path, map_location=device, weights_only=False)
    return {key: raw[key].detach() for key in ("albedo", "roughness", "environment")}


def train(targets, maps, optimizer, folder, iterations=10000, *, samples=8,
          corrected=False, exact_environment_tv=False):
    """전달받은 맵과 Adam으로 Stage-II 패치 학습을 수행한다.
    
    뷰 선택 → 패치 → 렌더링 → 손실 → backward → Adam → 제약 → 저장.
    초기화와 optimizer 구성은 main의 책임이며, 고정 targets는 수정하지 않는다."""

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    # 광원 표본은 별도 RNG를 사용하여 spp가 바뀌어도 패치/TV 난수와 분리한다.
    torch.manual_seed(20261110)
    light_rng = torch.Generator(device=maps["albedo"].device).manual_seed(20261111)
    albedo, environment, roughness = (maps[k] for k in ("albedo", "environment", "roughness"))
    coverage = torch.zeros(albedo.shape[:2], device=albedo.device, dtype=torch.bool)
    history, completed = [], 0
    start = time.time()

    # 뷰 선택부터 저장까지 순서대로 반복한다.
    for step in range(iterations):
        optimizer.zero_grad(set_to_none=True)

        # 1. 한 뷰와 전경 중심 패치를 선택한다.
        target = targets[int(torch.randint(len(targets), (1,)))]
        surface, reference, mask = patch(target)

        # 2. 같은 샘플로 확산/정반사 성분을 구하고 최종 예측을 합친다.
        diffuse, specular = components(surface, albedo, environment, roughness, samples, generator=light_rng,)
        prediction = diffuse + specular

        # 관측 범위 기록: bilinear 조회에 참여한 UV의 네 이웃 texel을 표시한다.
        # 이 기록은 진단용이며 렌더링이나 gradient에는 참여하지 않는다.
        with torch.no_grad():
            uv = surface.uv[mask].clone()
            if surface.flip_v:
                uv[:, 1] = 1 - uv[:, 1]
            xy = uv * uv.new_tensor([albedo.shape[1], albedo.shape[0]]) - .5
            for dy in (0, 1):
                for dx in (0, 1):
                    coverage[
                        (xy[:, 1].floor().long() + dy).clamp(0, albedo.shape[0] - 1),
                        (xy[:, 0].floor().long() + dx).clamp(0, albedo.shape[1] - 1),
                    ] = True

        # 3. 손실 → 역전파.
        objective, log_l1 = loss(prediction, reference, mask, surface, maps, step, 
                                 iterations,corrected=corrected, exact_environment_tv=exact_environment_tv,)
        objective.backward()

        # 4. Adam으로 갱신한 뒤 기존의 물리적 파라미터 범위로 제한한다.
        optimizer.step()
        with torch.no_grad():
            albedo.clamp_(0, 1)
            environment.clamp_(min=0)
            roughness.clamp_(.08, 1)

        # 5. 완료 횟수/이력을 기록하고 일정 간격으로 체크포인트를 저장한다.
        completed = step + 1
        if completed % 100 == 0 or completed == 1:
            row = dict(iteration=completed, loss=float(objective.detach()),
                       log_l1=float(log_l1.detach()), seconds=time.time() - start,
                       uv_texels_seen=int(coverage.sum()))
            history.append(row)
            print(folder.name, row, flush=True)

        if completed % 1000 == 0:
            save_checkpoint(folder / "checkpoint.pt", maps, optimizer, completed, history)

    save_checkpoint(folder / "checkpoint.pt", maps, optimizer, completed, history)
    (folder / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    # 실제 맵/이미지 저장은 main에서 수행한다. 여기서는 학습 중 관측한 UV 범위만 반환한다.
    
    return coverage

"""환경광: sRGB 변환, lat-long 방향/입체각 계산, 중요도 샘플링 분포를 담당한다."""

import math
import torch


def srgb_to_linear(rgb):
    # resize/조명 연산 전의 색 공간 변환. 분기점과 상수는 기존 EOTF를 유지한다.
    """sRGB 값을 선형 RGB로 변환한다. 보간·조명 계산 전에 적용한다."""

    return torch.where(rgb <= .04045, rgb / 12.92, ((rgb + .055).clamp_min(0) / 1.055).pow(2.4))


def linear_to_srgb(rgb):
    # 화면 표시용 OETF. 값의 clipping은 PNG 저장 단계에서만 수행한다.
    """선형 RGB를 표시용 sRGB로 변환한다. 학습 파라미터 자체를 덮어쓰지 않는다."""

    return torch.where(rgb <= .0031308, 12.92 * rgb, 1.055 * rgb.clamp_min(1e-12).pow(1 / 2.4) - .055)


def latlong_quadrature(height, width, *, device="cpu", dtype=torch.float32):
    edges = torch.arange(height + 1, device=device, dtype=dtype) * (math.pi / height)
    theta = (edges[:-1] + edges[1:]) / 2
    phi = (torch.arange(width, device=device, dtype=dtype) + .5) * (2 * math.pi / width)

    t, p = torch.meshgrid(theta, phi, indexing="ij")
    directions = torch.stack((t.sin() * p.sin(), t.cos(), t.sin() * p.cos()), -1)
    weights = ((edges[:-1].cos() - edges[1:].cos())[:, None].expand(height, width) * (2 * math.pi / width))
    
    return directions.reshape(-1, 3), weights.reshape(-1)


def proposal(environment):

    directions, solid_angles = latlong_quadrature(*environment.shape[:2], device=environment.device)
    mass = environment.detach().mean(-1).flatten().clamp_min(0) * solid_angles
    # 검은 환경맵에서도 multinomial에 유효한 확률분포를 전달한다.
    mass = torch.where(mass.sum() > 0, mass, solid_angles)

    importance_sampling_distribution = mass / mass.sum().clamp_min(1e-12)
    
    return directions, solid_angles, importance_sampling_distribution

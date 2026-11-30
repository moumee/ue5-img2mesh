import math
import torch
import torch.nn.functional as functional

def lambert_brdf(albedo_linear):
    #램버시안 
    return albedo_linear / math.pi

def ggx_distribution(NdotH, alpha):
    #미세면 분포항
    alpha_squared = alpha * alpha
    # NdotH²(alpha²-1)+1과 같은 식이다. 정반사 정점에서 뺄셈 상쇄를 줄인다.
    denominator = (1 - NdotH.square()) + alpha_squared * NdotH.square()
    return alpha_squared / (math.pi * denominator.square()).clamp_min(1e-20)

def smith_geometry(NdotL, NdotV, alpha):
    #masking shadowing
    alpha_squared = alpha * alpha
    root_L = torch.sqrt(alpha_squared + (1 - alpha_squared) * NdotL.square())
    root_V = torch.sqrt(alpha_squared + (1 - alpha_squared) * NdotV.square())
    G_L = 2 * NdotL / (NdotL + root_L).clamp_min(1e-8)
    G_V = 2 * NdotV / (NdotV + root_V).clamp_min(1e-8)
    return G_L * G_V

def schlick_fresnel(VdotH, F0=0.04):
    #원래는 메탈릭 맵에 따라서 값 바뀜, 일단 제한
    return F0 + (1 - F0) * (1 - VdotH.clamp(0, 1)).pow(5)

def ggx_specular(N, L, V, *, roughness=0.5, additive_epsilon=False):
    #러프니스 제곱해서 사용함
    roughness = torch.as_tensor(roughness, dtype=N.dtype, device=N.device)
    alpha = (roughness * roughness).clamp_min(1e-4)

    # N - 법선, L - 입사 방향, V - 시선, H - L V의 normalized
    H = functional.normalize(L + V, dim=-1, eps=1e-8)
    NdotL = (N * L).sum(-1).clamp(0, 1)
    NdotV = (N * V).sum(-1).clamp(0, 1)
    NdotH = (N * H).sum(-1).clamp(0, 1)
    VdotH = (V * H).sum(-1).clamp(0, 1)

    # 분포 D × Fresnel F × 미세면 가림 G로 정반사 BRDF를 구성한다.
    D = ggx_distribution(NdotH, alpha)
    F = schlick_fresnel(VdotH)
    G = smith_geometry(NdotL, NdotV, alpha)
    denominator = 4 * NdotL * NdotV
    denominator = denominator + 1e-8 if additive_epsilon else denominator.clamp_min(1e-8)
    specular = D * F * G / denominator

    # cosine term, 반구 밖이거나 half-vector가 정의되지 않으면 0이다.
    valid = (NdotL > 0) & (NdotV > 0) & ((L + V).square().sum(-1) > 1e-16)
    return torch.where(valid, specular, 0.0)

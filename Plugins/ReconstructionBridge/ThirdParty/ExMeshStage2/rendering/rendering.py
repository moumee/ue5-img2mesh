import torch

from rendering.brdf import ggx_specular, lambert_brdf
from rendering.environment import proposal
from rendering.rasterizer import sample_material, surface_slice


def components(surface, albedo, environment, roughness, samples=8, sampling=None, generator=None,):
    #1. 고정된 표면 속성과 UV에서 조회한 재질 값을 준비
    directions, solid_angles, mass = proposal(environment) if sampling is None else sampling
    mask = surface.mask
    normals = surface.normals_world[surface.inverse]
    view = surface.view_dir_world[mask]
    sampled_albedo = sample_material(surface, albedo)[mask]
    sampled_roughness = sample_material(surface, roughness)[mask]



    #2. 각 픽셀에서 environment map importance sampling
    indices = torch.multinomial(mass, len(normals) * samples, replacement=True, generator=generator,).reshape(len(normals), samples)
    lights = directions[indices]
    cosine = (normals[:, None] * lights).sum(-1).clamp(0, 1)
    incident = environment.reshape(-1, 3)[indices] * (solid_angles[indices] / mass[indices])[..., None]



    #3. 같은 입사광 표본으로 A/pi 확산항과 GGX 정반사 항을 각각 적분
    # 현재 실험의 확산항에는 별도의 (1-Fresnel) 감쇠를 곱하지 않는다.
    diffuse_radiance = lambert_brdf(sampled_albedo) * (incident * cosine[..., None]).mean(1)
    specular_brdf = ggx_specular(normals[:, None], lights, view[:, None], roughness=sampled_roughness,)
    specular_radiacne = (incident * (specular_brdf * cosine)[..., None]).mean(1)



    #4. 유효 픽셀의 계산 결과를 원래 framebuffer 위치에 배치
    diffuse_image = torch.zeros_like(surface.view_dir_world)
    specular_image = torch.zeros_like(diffuse_image)
    diffuse_image[mask] = diffuse_radiance
    specular_image[mask] = specular_radiacne
    return diffuse_image, specular_image


@torch.no_grad()
def full_render(target, maps, samples=1024):
    diffuse = torch.zeros_like(target["rgb"])
    specular = torch.zeros_like(diffuse)
    sampling = proposal(maps["environment"])

    # 재질과 조명은 고정한 채 행 구간만 바꾼다. 빈 배경 구간은 건너뛴다.
    for row in range(0, diffuse.shape[0], 4):
        region = (slice(row, row + 4), slice(None))
        if not target["surface"].mask[region].any():
            continue
        surface = surface_slice(target["surface"], target["normal_image"], region)
        
        diffuse[region], specular[region] = components(surface, maps["albedo"], maps["environment"], maps["roughness"],samples, sampling)

    return diffuse, specular

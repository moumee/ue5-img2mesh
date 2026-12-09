"""고정 데이터 준비: 메쉬와 카메라를 래스터화하고 뷰별 선형 RGB 정답을 만든다.

A/R/E의 생성은 담당하지 않는다. 반환된 표면 속성은 학습과 평가에서 재사용한다."""

from pathlib import Path
import torch
from data.data_io import (
    RGBATarget, load_colmap_model, load_obj_with_texture,
    load_rgba_target, resize_rgba_target, select_direction_views, valid_mask,
)
from rendering.environment import srgb_to_linear
from rendering.rasterizer import (
    camera_center_world, perspective_clip_vertices, prepare_surface,
    scale_intrinsics, world_to_camera,
)


@torch.no_grad()
def prepare(data_dir, *, height=768, width=1024, train_count=45, held_out_count=4,
            return_mesh=False):
    """고정 표면/선형 RGB 정답 목록과 원본 sRGB 텍스처를 반환한다.
    정답과 표면은 아래→위 framebuffer 행 순서이고, 텍스처는 위→아래 순서다.
    UV의 v 반전은 sample_material이 담당한다. coords와 normal_image는 고정 캐시다."""

    # 1. 입력과 기존 45/4 방향 기반 분할을 준비한다.
    data_dir = Path(data_dir)
    image_dir = data_dir / "images"
    cameras, views = load_colmap_model(data_dir / "sparse/0")
    train_views, held_views = select_direction_views(views, train_count, held_out_count)
    mesh = load_obj_with_texture(
        data_dir / "xatlas_version.obj",
        data_dir / "xatlas_version_texture.png", device="cuda",
    )

    # 2. 뷰마다 같은 기하를 해당 카메라로 투영한다.
    targets = []
    for index, view in enumerate(train_views + held_views):
        intrinsics = scale_intrinsics(cameras[view.camera_id], height, width)
        camera_vertices = world_to_camera(mesh.vertices, view.qvec, view.tvec)
        clip = perspective_clip_vertices(camera_vertices, intrinsics, height, width, .1, 10.)
        center = camera_center_world(
            view.qvec, view.tvec, dtype=mesh.vertices.dtype, device=mesh.vertices.device,
        )
        surface = prepare_surface(mesh, clip, height, width, camera_center=center, flip_v=True,
                                  retain_faces=return_mesh)

        # 3. 정답을 선형 RGB로 바꾼 뒤 alpha를 고려하여 축소한다.
        rgba = load_rgba_target(image_dir / view.name, device="cuda")
        rgba = RGBATarget(srgb_to_linear(rgba.rgb), rgba.alpha, rgba.mask)
        rgba = resize_rgba_target(rgba, height, width)

        # 4. GT와 래스터의 공통 전경만 손실에 사용한다.
        mask = valid_mask(rgba.mask, surface.mask)

        # 5. 패치/행 렌더에서 재사용할 고정 법선과 좌표를 캐시한다.
        normal_image = torch.zeros_like(rgba.rgb)
        normal_image[surface.mask] = surface.normals_world[surface.inverse]
        targets.append(dict(
            name=view.name, surface=surface, rgb=rgba.rgb, mask=mask,
            split="train" if index < len(train_views) else "held_out",
            coords=mask.nonzero(), normal_image=normal_image,
        ))

    return targets, mesh if return_mesh else mesh.rgb_texture

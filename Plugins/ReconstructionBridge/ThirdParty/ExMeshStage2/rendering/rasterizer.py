"""고정 기하: COLMAP 투영 → 래스터화 → 월드 표면 속성 → UV 재질 조회.

표면의 위치·법선·시선은 고정하고, 학습 가능한 A/R/E를 여기에 저장하지 않는다."""


from dataclasses import dataclass
import torch.nn.functional as F

import torch
import nvdiffrast.torch as dr


def qvec_to_rotation_matrix(qvec, *, dtype=torch.float64, device="cpu"):
    """COLMAP quaternion (qw,qx,qy,qz)를 월드→카메라 회전 [3,3]으로 바꾼다."""

    q = torch.as_tensor(qvec, dtype=dtype, device=device)

    w, x, y, z = q / q.norm()

    return torch.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        )
    ).reshape(3, 3)


def world_to_camera(vertices, qvec, tvec):
    rotation = qvec_to_rotation_matrix(qvec, dtype=vertices.dtype, device=vertices.device)
    return vertices @ rotation.T + vertices.new_tensor(tvec)


def camera_center_world(qvec, tvec, *, dtype=torch.float64, device="cpu"):
    rotation = qvec_to_rotation_matrix(qvec, dtype=dtype, device=device)
    translation = torch.as_tensor(tvec, dtype=dtype, device=device)
    return -(rotation.T @ translation)


def scale_intrinsics(camera, height, width):
    sx, sy = width / camera.width, height / camera.height
    return camera.fx * sx, camera.fy * sy, camera.cx * sx, camera.cy * sy


def perspective_clip_vertices(camera_vertices, intrinsics, height, width, near, far):
    fx, fy, cx, cy = intrinsics
    x, y, z = camera_vertices.unbind(-1)
    # COLMAP의 아래쪽 영상 y를 OpenGL 위쪽 y로 바꾸고 깊이 범위를 맞춘다.
    return torch.stack(
        (
            2 * fx / width * x + (2 * cx / width - 1) * z,
            -2 * fy / height * y + (1 - 2 * cy / height) * z,
            (far + near) / (far - near) * z - 2 * far * near / (far - near),
            z,
        ),
        -1,
    ).contiguous()


def rasterize_geometry(V, F, height=512, width=512, *, context=None):
    positions = V.float()
    if V.shape[1] == 3:
        positions = torch.cat((positions, torch.ones_like(positions[:, :1])), dim=1)
    if context is None:
        context = dr.RasterizeCudaContext(device=V.device)

    rast, _ = dr.rasterize(
        context, positions[None].contiguous(), F.int().contiguous(), (height, width),
    )

    return rast


def rasterize_uv(
    V: torch.Tensor,
    F: torch.Tensor,
    U: torch.Tensor,
    Phi: torch.Tensor,
    height: int = 512,
    width: int = 512,
    *,
    rast: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """같은 래스터에서 면 번호, 무게중심 좌표, perspective-correct UV, mask를 구한다.
    
    F는 기하 인덱스, Phi는 독립적인 UV 인덱스이므로 서로 대체하지 않는다."""


    if rast is None:
        rast = rasterize_geometry(V, F, height, width)
    face_index = rast[0, :, :, 3].long() - 1

    mask = face_index >= 0

    # 세 번째 무게중심 좌표는 1-b1-b2이며 배경의 좌표는 0으로 둔다.
    barycentric = torch.cat(
        (rast[0, :, :, :2], 1.0 - rast[0, :, :, :2].sum(dim=-1, keepdim=True)),
        dim=-1,
    )

    barycentric = torch.where(mask[..., None], barycentric, 0.0)

    # UV 꼭짓점은 기하 인덱스 F가 아닌 독립적인 Phi 인덱스로 보간한다.
    uv, _ = dr.interpolate(U.float()[None].contiguous(), rast, Phi.int().contiguous())
    uv = uv[0]

    return face_index, barycentric, uv, mask


@dataclass(frozen=True)
class DiffuseSurface:
    """고정 표면 자료. 이름은 기존 API를 유지하며 Diffuse와 Specular가 함께 사용한다.
    
    uv/mask/position/view는 framebuffer 기준이고, inverse는 픽셀→고유 면 매핑이다."""

    uv: torch.Tensor
    mask: torch.Tensor
    normals_world: torch.Tensor  # 보이는 고유 면의 월드 법선; 카메라 공간 법선이 아님
    inverse: torch.Tensor       # 유효 픽셀 → 고유 면 법선 인덱스
    flip_v: bool
    position_world: torch.Tensor  # [H,W,3], 아래→위; 배경은 0
    view_dir_world: torch.Tensor  # [H,W,3], 표면→카메라; 유효하지 않으면 0


    face_index: torch.Tensor | None = None
    barycentric: torch.Tensor | None = None


@torch.no_grad()
def prepare_surface(mesh, clip_vertices, height, width, *, camera_center, flip_v=True,
                    retain_faces=False):
    """한 번의 래스터 결과로 UV, 월드 위치/법선, 표면→카메라 시선을 준비한다."""

    # 하나의 래스터를 공유하여 UV와 기하 속성의 perspective 보간을 일치시킨다.
    rast = rasterize_geometry(clip_vertices, mesh.faces, height, width)
    index, barycentric, uv, mask = rasterize_uv(
        clip_vertices, mesh.faces, mesh.uv_coords, mesh.uv_indices,
        height, width, rast=rast,
    )

    # 같은 perspective-correct 래스터에서 월드 위치도 보간한다.
    position, _ = dr.interpolate(
        mesh.vertices.float()[None].contiguous(), rast, mesh.faces.int().contiguous(),
    )
    position_world = torch.where(mask[..., None], position[0], 0.0)
    center = torch.as_tensor(camera_center, dtype=position_world.dtype,
                             device=position_world.device)

    # GGX의 V는 카메라→표면이 아니라 표면→카메라 방향이다.
    delta = center - position_world
    length = torch.linalg.vector_norm(delta, dim=-1, keepdim=True)
    valid_view = mask[..., None] & (length > 1e-12)
    view_dir_world = torch.where(valid_view, delta / length.clamp_min(1e-12), 0.0)


    # 면 법선은 한 번만 보관하고 inverse로 각 픽셀의 법선을 조회한다.
    visible, inverse = index[mask].unique(return_inverse=True)
    normals = face_normals(mesh.vertices, mesh.faces)[visible]
    return DiffuseSurface(uv, mask, normals, inverse, flip_v, position_world, view_dir_world,
                          index.int() if retain_faces else None,
                          barycentric if retain_faces else None)


def sample_material(surface, texture):
    """현재 색 공간 그대로 linear/clamp UV 보간을 수행한다.
    
    flip_v로 텍스처 방향을 맞춘다. 배경의 0.25는 기존 값이며 렌더링 mask에서 제외된다."""


    uv = surface.uv

    if surface.flip_v:
        uv = torch.stack((uv[..., 0], 1 - uv[..., 1]), -1)

    sampled = dr.texture(
        texture[None].contiguous(), uv[None].contiguous(),
        filter_mode="linear", boundary_mode="clamp",
    )[0]

    return torch.where(surface.mask[..., None], sampled, .25)

def face_normals(vertices_world, faces):
    """메쉬 삼각형의 월드 단위 면 법선 [면 수,3]을 구한다."""

    corners = vertices_world[faces.long()]
    cross = torch.linalg.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    return F.normalize(cross, dim=-1)


def surface_slice(surface, normal_image, region):
    """패치/행 구간의 고정 속성을 자르고, 그 구간의 픽셀→법선 인덱스를 다시 만든다."""

    mask = surface.mask[region]
    normals = normal_image[region][mask]
    return DiffuseSurface(
        surface.uv[region], mask, normals,
        torch.arange(len(normals), device=mask.device), surface.flip_v,
        surface.position_world[region], surface.view_dir_world[region],
    )

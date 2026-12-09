"""입력 읽기: COLMAP 카메라, 독립적인 메쉬/UV 인덱스, RGBA 정답을 준비한다.

삼각형 OBJ, PINHOLE 카메라, alpha가 있는 정답 이미지를 입력으로 사용한다."""


from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from rendering.rasterizer import qvec_to_rotation_matrix


@dataclass(frozen=True)
class PinholeCamera:
    """왜곡 보정된 PINHOLE 카메라의 해상도와 내부 파라미터(fx, fy, cx, cy)."""


    camera_id: int
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float


@dataclass(frozen=True)
class ColmapView:
    """한 이미지의 월드→카메라 자세(qvec, tvec)와 COLMAP 관측 정보."""


    image_id: int
    camera_id: int
    name: str
    qvec: tuple
    tvec: tuple
    observations: tuple


def load_colmap_model(model_dir):
    """COLMAP PINHOLE 텍스트의 카메라와 이미지 자세를 읽는다."""


    model_dir = Path(model_dir)

    # 카메라 ID와 PINHOLE 내부 파라미터를 읽는다.
    cameras = {}
    for line in (model_dir / "cameras.txt").read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        a = line.split()
        camera = PinholeCamera(int(a[0]), int(a[2]), int(a[3]), *map(float, a[4:]))
        cameras[camera.camera_id] = camera
    # 각 이미지 자세 다음에는 관측 행이 온다. 빈 관측 행도 유효하므로 건너뛰지 않는다.
    views = []
    
    with (model_dir / "images.txt").open(encoding="utf-8") as stream:
        while True:
            line = stream.readline()
            if not line:
                break
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            a = line.split(maxsplit=9)
            observation_line = stream.readline()
            o = observation_line.split()
            view = ColmapView(
                int(a[0]),
                int(a[8]),
                a[9].strip(),
                tuple(map(float, a[1:5])),
                tuple(map(float, a[5:8])),
                tuple(
                    (float(o[i]), float(o[i + 1]), int(o[i + 2]))
                    for i in range(0, len(o), 3)
                ),
            )
            views.append(view)
    return cameras, sorted(views, key=lambda v: v.name)


@dataclass
class MeshUVCarrier:
    """독립적인 기하/UV 인덱스와 원본 sRGB 텍스처를 보관하는 입력 자료."""


    vertices: torch.Tensor
    faces: torch.Tensor
    uv_coords: torch.Tensor
    uv_indices: torch.Tensor
    rgb_texture: torch.Tensor


def load_obj_with_texture(
    obj_path: str | Path,
    texture_path: str | Path,
    device: str | torch.device = "cpu",
) -> MeshUVCarrier:
    """삼각형 OBJ와 RGB 텍스처를 읽는다. 기하와 UV의 인덱스를 분리해서 유지한다."""

    vertices: list[list[float]] = []
    uv_coords: list[list[float]] = []
    faces: list[list[int]] = []
    uv_indices: list[list[int]] = []

    # 기하 정점(v), UV(vt), 삼각형의 독립 인덱스(f)를 구분해서 읽는다.
    with Path(obj_path).open("r", encoding="utf-8") as obj_file:
        for line in obj_file:
            parts = line.split("#", 1)[0].split()
            if not parts:
                continue

            if parts[0] == "v":
                vertices.append([float(value) for value in parts[1:4]])

            elif parts[0] == "vt":
                uv_coords.append([float(value) for value in parts[1:3]])

            elif parts[0] == "f":
                face: list[int] = []
                face_uv: list[int] = []
                for corner in parts[1:]:
                    fields = corner.split("/")
                    face.append(int(fields[0]) - 1)
                    face_uv.append(int(fields[1]) - 1)
                faces.append(face)
                uv_indices.append(face_uv)

    
    # RGB 텍스처는 아직 sRGB이다. 선형화는 PBR 초기화에서 한 번만 수행한다.
    with Image.open(texture_path) as image:
        rgb = image.convert("RGB")
        width, height = rgb.size
        pixels = bytearray(rgb.tobytes())
    rgb_texture = torch.frombuffer(pixels, dtype=torch.uint8).reshape(height, width, 3)

    return MeshUVCarrier(
        vertices=torch.tensor(vertices, dtype=torch.float32, device=device),
        faces=torch.tensor(faces, dtype=torch.int32, device=device),
        uv_coords=torch.tensor(uv_coords, dtype=torch.float32, device=device),
        uv_indices=torch.tensor(uv_indices, dtype=torch.int32, device=device),
        rgb_texture=rgb_texture.to(device=device, dtype=torch.float32).div_(255),
    )


@dataclass
class RGBATarget:
    """정답의 RGB [H,W,3], 부드러운 alpha [H,W], boolean mask [H,W]."""

    rgb: torch.Tensor
    alpha: torch.Tensor
    mask: torch.Tensor


def load_rgba_target(path, *, device="cpu", threshold=.5):
    """실제 alpha 채널이 있는 정답을 읽고, framebuffer에 맞게 행을 상하 반전한다."""

    with Image.open(path) as image:
        pixels = torch.from_numpy(np.array(image.convert("RGBA"))).to(device=device, dtype=torch.float32) / 255
    pixels = pixels.flip(0)
    return RGBATarget(pixels[..., :3], pixels[..., 3], pixels[..., 3] > threshold)


def select_direction_views(views, train_count=45, held_out_count=4):
    """카메라 광축 방향의 farthest-point sampling으로 기존 train/held-out 분할을 재현한다."""

    views = sorted(views, key=lambda v: v.name)
    directions = torch.stack([qvec_to_rotation_matrix(v.qvec)[2] for v in views])
    chosen = [0]
    while len(chosen) < train_count + held_out_count:
        distance = (1 - directions @ directions[chosen].T).amin(1)
        distance[chosen] = -1
        chosen.append(int(distance.argmax()))
    return (
        [views[i] for i in chosen[:train_count]],
        [views[i] for i in chosen[train_count:]],
    )


def resize_rgba_target(target, height, width):
    """alpha를 먼저 곱한 선형 RGB를 area 축소하여 실루엣 경계의 색 번짐을 줄인다."""


    def resize(x):
        """채널 마지막 [H,W,C] 자료를 area 필터로 축소하고 원래 축 순서로 돌려놓는다."""

        return F.interpolate(
            x.permute(2, 0, 1)[None], (height, width), mode="area"
        )[0].permute(1, 2, 0)

    alpha = resize(target.alpha[..., None])[..., 0]
    rgb = resize(target.rgb * target.alpha[..., None]) / alpha[..., None].clamp_min(
        1e-8
    )
    return RGBATarget(rgb, alpha, alpha > 0.5)


def valid_mask(gt, rendered):
    """정답과 렌더링의 공통 전경을 반환한다."""
    return gt & rendered

"""출력 저장: 계산용 Linear/HDR 텐서와 화면 표시용 sRGB 이미지를 구분한다."""

from PIL import Image
import torch

from rendering.environment import linear_to_srgb


def write_png(path, rgb):
    """위에서 아래로 정렬된 RGB를 8비트 PNG로 저장한다. 원본 텐서는 보존한다."""
    pixels = (rgb.detach().clamp(0, 1) * 255).byte().cpu().numpy()
    Image.fromarray(pixels).save(path)


def save_linear(path, tensor, *, framebuffer=False):
    """미리보기만 sRGB로 변환한다. framebuffer 영상은 상하 반전하여 저장한다."""
    image = linear_to_srgb(tensor.detach()).clamp(0, 1)
    if framebuffer:
        image = image.flip(0)

    write_png(path, image)


def save_tensor(path, tensor):
    """색 변환이나 clipping 없이 원래 값과 행 방향을 CPU 텐서로 보존한다."""
    torch.save(tensor.detach().cpu(), path)


def save_pbr_maps(folder, maps, coverage=None):
    """학습된 A/R/E와 선택적인 UV 관측 범위를 한 경로에서 저장한다."""
    folder.mkdir(parents=True, exist_ok=True)

    # Albedo와 환경맵: 수치 분석용 원본과 표시용 sRGB 미리보기.
    albedo = maps["albedo"]
    environment = maps["environment"]
    save_tensor(folder / "albedo_linear.pt", albedo)
    save_tensor(folder / "environment_linear.pt", environment)
    save_linear(folder / "albedo.png", albedo)
    save_linear(folder / "environment.png", environment)

    # Roughness는 색이 아닌 스칼라 값이므로 PNG에도 sRGB 변환을 적용하지 않는다.
    save_tensor(folder / "roughness_linear.pt", maps["roughness"])
    write_png(folder / "roughness.png", maps["roughness"].expand(-1, -1, 3))

    if coverage is not None:
        save_tensor(folder / "uv_coverage.pt", coverage)

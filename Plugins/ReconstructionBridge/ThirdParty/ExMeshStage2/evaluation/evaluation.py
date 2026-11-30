"""평가: held-out 뷰를 렌더링하고 선형 RGB 지표와 Diffuse/Specular/잔차를 저장한다.

PNG의 표시용 변환과 수치 분석용 텐서 저장을 구분한다."""

import json
import math
from pathlib import Path
import numpy as np
import torch
from training.optimization import ssim, tv
from rendering.rendering import full_render
from evaluation.outputs import save_linear, save_tensor


def metrics(prediction, reference, mask):
    """유효 전경의 선형 RGB L1, 단위 peak PSNR, 지역 3×3 SSIM을 구한다."""

    difference = prediction[mask] - reference[mask]
    mse = float(difference.square().mean())
    return dict(l1=float(difference.abs().mean()),
                psnr=-10 * math.log10(max(mse, 1e-12)),
                ssim=float(ssim(prediction, reference, mask)))


@torch.no_grad()
def evaluate_and_save(targets, maps, folder, *, samples=1024):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    # 맵의 변화량은 구조/노이즈 참고치다. 물리적 재질 정답 오차로 해석하지 않는다.
    proxies = {}
    for key, value in maps.items():
        neighbor_mean = (value[:-2, 1:-1] + value[2:, 1:-1] + value[1:-1, :-2] + value[1:-1, 2:]) / 4
        laplacian = value[1:-1, 1:-1] - neighbor_mean

        proxies[key] = dict(
            tv=float(tv(value)),
            laplacian_rms=float(laplacian.square().mean().sqrt()),
            mean=float(value.mean()),
            maximum=float(value.max()),
        )

    # 학습에서 제외한 held-out 뷰만 평가한다.
    rows = []
    for target in targets:
        if target["split"] != "held_out":
            continue
        mask, reference = target["mask"], target["rgb"]

        # 같은 평가 seed와 같은 렌더러를 사용한다. CUDA 표본의 완전한 재현성은 별도 한계다.
        torch.manual_seed(98765)
        diffuse, specular = full_render(target, maps, samples=samples)
        total = diffuse + specular

        # 선형 RGB 지표를 계산한 뒤 성분/잔차의 원본 수치를 저장한다.
        rows.append(dict(name=target["name"], **metrics(total, reference, mask)))
        destination = folder / "validation" / Path(target["name"]).stem
        destination.mkdir(parents=True, exist_ok=True)
        images = dict(
            gt=reference,
            pbr_total=total,
            residual_abs=(reference - total).abs(),
            pbr_diffuse=diffuse,
            pbr_specular=specular,
            residual_signed=reference - total,
        )

        # .pt/.npy는 원본 값, PNG만 unit-exposure sRGB 미리보기다.
        panels = []
        for key, image in images.items():
            image = torch.where(mask[..., None], image, 0)
            save_tensor(destination / (key + "_linear.pt"), image)
            np.save(destination / (key + "_linear.npy"), image.cpu().numpy())
            if key != "residual_signed":
                save_linear(destination / (key + ".png"), image, framebuffer=True)
                panels.append(image)
        save_tensor(destination / "mask.pt", mask)
        save_linear(destination / "comparison.png", torch.cat(panels, 1), framebuffer=True)
        (destination / "display.json").write_text(
            json.dumps(dict(
                order=list(images)[:-1], exposure=1, samples=samples,
                linear="unscaled float32 bottom-up; signed residual retained",
            )),
            encoding="utf-8",
        )
        print("evaluate", folder.name, rows[-1], flush=True)


    # 픽셀 전체를 합치는 대신 기존 절차처럼 뷰별 지표를 평균한다.
    report = dict(
        validation={
            key: sum(row[key] for row in rows) / len(rows)
            for key in ("l1", "psnr", "ssim")
        },
        views=rows,
        map_structure_proxies=proxies,
    )
    (folder / "metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8",
    )
    return report

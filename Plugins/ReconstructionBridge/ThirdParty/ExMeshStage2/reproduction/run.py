# Modified for integration freeze: experiment CLI removed; progress callback added.
"""Train and evaluate an isolated ExMesh++ Stage-II experiment."""

import csv
import json
from pathlib import Path
import time

from PIL import Image, ImageDraw
import torch

from data.prepare_step5 import prepare
from evaluation.evaluation import metrics
from evaluation.outputs import save_linear, save_pbr_maps, save_tensor, write_png
from rendering.rasterizer import sample_material
from reproduction.objective import indirect_weight, losses, projected_tv
from reproduction.renderer import Renderer
from training.optimization import initialize_pbr_maps, tv


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def save_checkpoint(folder, maps, optimizer, completed, history, config, coverage, *, filename="checkpoint.pt", training_report=None):
    temporary = folder / (filename + ".tmp")
    torch.save(dict(**{key: value.detach() for key, value in maps.items()},
                    optimizer=optimizer.state_dict(), iterations=completed, history=history,
                    configuration=config, coverage=coverage, training_report=training_report), temporary)
    temporary.replace(folder / filename)


def choose_region(target, size, generator):
    height, width = target["mask"].shape
    coords = target["coords"]
    center = coords[int(torch.randint(len(coords), (), generator=generator))]
    row, col = center.tolist()
    # Align the crop to the fixed half-resolution grid used in evaluation.
    row = min(max(row - size // 2, 0), height - size) // 2 * 2
    col = min(max(col - size // 2, 0), width - size) // 2 * 2
    return slice(row, row + size), slice(col, col + size)


def mark_coverage(coverage, uv):
    with torch.no_grad():
        row = ((1 - uv[:, 1]) * coverage.shape[0] - .5).floor().long()
        col = (uv[:, 0] * coverage.shape[1] - .5).floor().long()
        for dy, dx in ((0, 0), (0, 1), (1, 0), (1, 1)):
            coverage[(row + dy).clamp(0, coverage.shape[0] - 1),
                     (col + dx).clamp(0, coverage.shape[1] - 1)] = True


def training(targets, mesh, renderer, config, folder, *, progress=None):
    maps = initialize_pbr_maps(mesh.rgb_texture, texture_size=config["texture_size"],
                               environment_size=tuple(config["environment_size"]))
    if config["mode"] in {"normal", "normal_visibility", "full"}:
        maps["normal"] = (maps["albedo"].new_tensor([.5, .5, 1.])
                          .expand_as(maps["albedo"]).clone().requires_grad_())
    material = [value for key, value in maps.items() if key != "environment"]
    optimizer = torch.optim.Adam([dict(params=material, lr=config.get("material_lr", .0025)),
                                  dict(params=[maps["environment"]], lr=config.get("environment_lr", .015))])
    view_rng = torch.Generator().manual_seed(config["seed"])
    direct_rng = torch.Generator(device="cuda").manual_seed(config["seed"] + 1)
    bounce_rng = torch.Generator(device="cuda").manual_seed(config["seed"] + 2)
    coverage = torch.zeros_like(maps["roughness"][..., 0], dtype=torch.bool)
    history = []
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for step in range(config["iterations"]):
        target = targets[int(torch.randint(len(targets), (), generator=view_rng))]
        if config["patch_size"]:
            region = choose_region(target, config["patch_size"], view_rng)
        else:
            height, width = target["mask"].shape
            region = (slice(0, height), slice(0, width))
        mask = target["mask"][region]
        optimizer.zero_grad(set_to_none=True)
        weight = indirect_weight(step) if renderer.mode == "full" else 0.
        prediction, surface = renderer.patch(target, region, maps, direct_rng, bounce_rng,
                                             config["direct_samples"], weight)
        mark_coverage(coverage, surface.uv[mask])
        loss, terms = losses(prediction, target["rgb"][region], mask, surface, maps,
                             step, config.get("chroma_horizon", config["iterations"]), config["regularizer"])
        loss.backward()
        if step < 4 or (step + 1) % config.get("log_every", 25) == 0 or step + 1 == config["iterations"]:
            gradients = {f"grad_{key}": float(value.grad.norm()) for key, value in maps.items()}
            record = dict(step=step + 1, objective=float(loss.detach()), indirect_weight=weight,
                          **{key: float(value.detach()) for key, value in terms.items()}, **gradients)
            if not all(torch.isfinite(torch.tensor(list(record.values())))):
                raise FloatingPointError(f"Nonfinite optimization state at update {step + 1}")
            history.append(record)
        optimizer.step()
        with torch.no_grad():
            maps["albedo"].clamp_(0, 1)
            maps["roughness"].clamp_(.08, 1)
            maps["environment"].clamp_(min=0)
            if "normal" in maps:
                maps["normal"][..., :2].clamp_(0, 1)
                maps["normal"][..., 2].clamp_(.5001, 1)
        completed = step + 1
        if progress and (completed % 25 == 0 or completed == config["iterations"]):
            progress(completed, config["iterations"])
        if completed in config.get("checkpoint_updates", []):
            torch.cuda.synchronize()
            snapshot_report = dict(seconds=time.perf_counter() - start,
                                   cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                                   cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved())
            save_checkpoint(folder, maps, optimizer, completed, history, config, coverage,
                            filename=f"checkpoint_{completed:04d}.pt", training_report=snapshot_report)
            print(f"{folder.name}: saved update {completed}", flush=True)
        if completed % 1000 == 0 or completed == config["iterations"]:
            save_checkpoint(folder, maps, optimizer, completed, history, config, coverage)
            print(f"{folder.name}: {completed} updates in {time.perf_counter() - start:.1f}s", flush=True)

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    save_history(folder, history)
    report = dict(seconds=elapsed,
                  cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                  cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                  directly_observed_texel_fraction=float(coverage.float().mean()))
    return maps, coverage, report


def save_history(folder, history):
    csv_columns = list(dict.fromkeys(key for row in history for key in row))
    with (folder / "history.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_columns)
        writer.writeheader()
        writer.writerows(history)
    loss_plot(folder / "loss_curves.png", history)


def loss_plot(path, history):
    keys = [key for key in ("objective", "log_l1", "d_ssim", "material_tv", "environment_tv", "chroma")
            if key in history[0]]
    if not keys:
        return
    image = Image.new("RGB", (720, 150 * len(keys)), "white")
    draw = ImageDraw.Draw(image)
    for index, key in enumerate(keys):
        values = [row[key] for row in history]
        bottom, minimum, maximum = 150 * index + 137, min(values), max(values)
        draw.text((20, bottom - 115), f"{key}   {minimum:.4g} to {maximum:.4g}", fill="black")
        draw.line((20, bottom, 700, bottom), fill="#aaaaaa")
        points = [(20 + 680 * (row["step"] - 1) / max(history[-1]["step"] - 1, 1),
                   bottom - 92 * (value - minimum) / max(maximum - minimum, 1e-10))
                  for row, value in zip(history, values)]
        draw.line(points, fill="#31598a", width=2)
    draw.text((20, image.height - 13), f"Update 1 to {history[-1]['step']}", fill="black")
    image.save(path)


def distribution(value, lower, upper):
    center = value[1:-1, 1:-1]
    neighbors = (value[:-2, 1:-1] + value[2:, 1:-1]
                 + value[1:-1, :-2] + value[1:-1, 2:]) / 4
    flat = value.flatten()
    # Distribution sketch avoids sorting every sample in a 2K atlas.
    stride = max(flat.numel() // 100000, 1)
    quantiles = torch.quantile(flat[::stride], flat.new_tensor([.01, .5, .99])).tolist()
    return dict(tv=float(tv(value)), laplacian_rms=float((center - neighbors).square().mean().sqrt()),
                mean=float(value.mean()), minimum=float(value.min()), maximum=float(value.max()),
                p01=quantiles[0], p50=quantiles[1], p99=quantiles[2],
                lower_fraction=float((value <= lower + 1e-6).float().mean()),
                upper_fraction=(float((value >= upper - 1e-6).float().mean()) if upper else None))


@torch.no_grad()
def evaluate(targets, renderer, maps, config, folder):
    save_pbr_maps(folder, maps)
    if "normal" in maps:
        save_tensor(folder / "normal_encoded.pt", maps["normal"])
        write_png(folder / "normal.png", maps["normal"])
    maps_report = {
        key: distribution(value, .08 if key == "roughness" else 0., None if key == "environment" else 1.)
        for key, value in maps.items()
    }
    rows = []
    torch.cuda.reset_peak_memory_stats()
    for target in targets:
        if config["eval_split"] == "held_out" and target["split"] == "train":
            continue
        if not len(target["coords"]):
            raise ValueError(f"No overlapping foreground in {target['name']}")
        mask, reference = target["mask"], target["rgb"]
        start = time.perf_counter()
        images = renderer.image(target, maps, config["eval_samples"])
        torch.cuda.synchronize()
        duration = time.perf_counter() - start
        images = {key: torch.where(mask[..., None], image, 0) for key, image in images.items()}
        reference = torch.where(mask[..., None], reference, 0)
        material_tv = {key: float(projected_tv(sample_material(target["surface"], value), mask))
                       for key, value in maps.items() if key != "environment"}
        scores = {} if config["relight"] else metrics(images["final"], reference, mask)
        rows.append(dict(name=target["name"], split=target["split"], render_seconds=duration,
                         projected_tv=material_tv, **scores))
        if target["split"] == "held_out":
            destination = folder / target["split"] / Path(target["name"]).stem
            destination.mkdir(parents=True)
            output_images = images if config["relight"] else dict(gt=reference, **images)
            for key, image in output_images.items():
                save_tensor(destination / f"{key}_linear.pt", image)
                save_linear(destination / f"{key}.png", image, framebuffer=True)
            save_tensor(destination / "mask.pt", mask)
            if scores:
                save_linear(destination / "comparison.png", torch.cat((reference, images["final"]), 1),
                            framebuffer=True)
                print(f"{folder.name}: {target['name']} PSNR={scores['psnr']:.2f}", flush=True)
    aggregates = {}
    for split in ("train", "held_out"):
        selected = [row for row in rows if row["split"] == split]
        if selected:
            aggregates[split] = {key: sum(row[key] for row in selected) / len(selected)
                                 for key in ("l1", "psnr", "ssim", "render_seconds")
                                 if key in selected[0]}
    return dict(**aggregates, views=rows, map_structure_proxies=maps_report,
                cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated())


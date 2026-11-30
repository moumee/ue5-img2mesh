"""Independent Stage-II integration entry point."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback

from production import production_config


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def emit(folder, stage, completed=0, total=1000, status="running"):
    value = dict(status=status, stage=stage, completed_iterations=completed,
                 total_iterations=total, training_percent=100 * completed / total)
    write_json(folder / "progress.json", value)
    print(json.dumps(dict(event="progress", **value)), flush=True)


def execute(input_dir, folder, config):
    from input_contract import validate_input
    config["input_summary"] = validate_input(input_dir)
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA-enabled PyTorch and an NVIDIA GPU are required")
    from data.prepare_step5 import prepare
    from evaluation.outputs import save_tensor
    from reproduction.renderer import Renderer
    from reproduction.run import training, evaluate

    torch.set_num_threads(4)
    torch.manual_seed(config["seed"])
    config.update(torch_version=str(torch.__version__), cuda_version=torch.version.cuda,
                  cuda_device=torch.cuda.get_device_name())
    write_json(folder / "configuration.json", config)
    emit(folder, "preparing")
    targets, mesh = prepare(input_dir, height=config["height"], width=config["width"], return_mesh=True)
    if len(targets) != 49 or any(not len(t["coords"]) for t in targets):
        raise ValueError("All 49 selected views require overlapping alpha and rasterized foreground")
    config.update(train=[t["name"] for t in targets if t["split"] == "train"],
                  held_out=[t["name"] for t in targets if t["split"] == "held_out"])
    write_json(folder / "configuration.json", config)
    renderer = Renderer(mesh, "direct")
    emit(folder, "training")
    maps, coverage, training_report = training(
        [t for t in targets if t["split"] == "train"], mesh, renderer, config, folder,
        progress=lambda done, total: emit(folder, "training", done, total),
    )
    save_tensor(folder / "uv_coverage.pt", coverage)
    emit(folder, "evaluating", config["iterations"])
    report = evaluate(targets, renderer, maps, config, folder)
    report["training_run"] = training_report
    write_json(folder / "metrics.json", report)
    # Portable, linear HDR artifact. PNG remains a clipped sRGB preview only.
    import numpy as np
    np.save(folder / "environment_linear.npy", maps["environment"].detach().cpu().numpy(), allow_pickle=False)
    outputs = {key: str((folder / name).resolve()) for key, name in dict(
        albedo="albedo.png", roughness="roughness.png", environment="environment_linear.npy",
        environment_preview="environment.png", configuration="configuration.json", metrics="metrics.json",
        coverage="uv_coverage.pt",
    ).items()}
    if not all(Path(p).is_file() for p in outputs.values()):
        raise RuntimeError("Required output artifact is missing")
    return outputs


def main(argv=None):
    parser = argparse.ArgumentParser(description="Frozen EXP06 T1 Stage-II backend (CUDA required)")
    parser.add_argument("--input", required=True, type=Path, help="Existing loader input directory")
    parser.add_argument("--output", required=True, type=Path, help="New, nonexistent output directory")
    args = parser.parse_args(argv)
    input_dir, folder = args.input.resolve(), args.output.resolve()
    if folder == input_dir or folder.is_relative_to(input_dir) or input_dir.is_relative_to(folder):
        parser.error("Input and output directory trees must be separate")
    try:
        folder.mkdir(parents=True, exist_ok=False)
    except OSError as exc:
        print(f"Cannot create a new output directory: {exc}", file=sys.stderr)
        return 2
    started = time.perf_counter()
    config = production_config()
    root = Path(__file__).resolve().parent
    source_paths = list(root.glob("*.py")) + [
        p for package in ("data", "rendering", "training", "evaluation", "reproduction")
        for p in (root / package).glob("*.py")
    ]
    config.update(input=str(input_dir), output=str(folder), source_sha256={
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(source_paths)
    })
    result = dict(schema_version=1, preset=config["preset"], input=str(input_dir),
                  output=str(folder), configuration=str(folder / "configuration.json"), outputs={})
    try:
        write_json(folder / "configuration.json", config)
        emit(folder, "validating")
        result["outputs"] = execute(input_dir, folder, config)
        result.update(status="success", seconds=time.perf_counter() - started, completed_iterations=1000)
        write_json(folder / "result.json", result)
        emit(folder, "complete", 1000, status="success")
        print(json.dumps(dict(event="result", **result)), flush=True)
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        result.update(status="failed", seconds=time.perf_counter() - started,
                      error=dict(type=type(exc).__name__, message=str(exc)))
        write_json(folder / "result.json", result)
        previous = json.loads((folder / "progress.json").read_text()) if (folder / "progress.json").exists() else {}
        emit(folder, "failed", previous.get("completed_iterations", 0), status="failed")
        traceback.print_exc()
        print(json.dumps(dict(event="result", **result)), flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())

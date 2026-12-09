"""Editor-only PPQ / quick-generation (Pixal3D or TripoSR) LOD pipeline for ReconstructionBridge.

Copy next to reconstruction_bridge.py. Configure once with configure_lod_v2().
The existing ExMesh training/export and legacy Auto LOD commands are unchanged.
"""

import hashlib
import json
import os
import queue
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path

import unreal
import reconstruction_bridge as bridge


_SETTINGS = (Path(unreal.Paths.convert_relative_path_to_full(
    unreal.Paths.project_saved_dir())) / "ExMeshLOD" / "settings.json")
_STATE_FILE = _SETTINGS.parent / "latest_state.json"
_job = None
_tick_handle = None


def _absolute(value, label):
    path = Path(str(value)).expanduser()
    if not path.is_absolute():
        raise ValueError(f"{label} must be an absolute path: {path}")
    return path


def configure_lod_v2(exmesh_python, exmesh_root, triposr_python=None,
                     triposr_repo=None, hf_home=None, u2net_home=None,
                     work_dir=None, comfyui_python=None, comfyui_repo=None):
    """Persist local machine paths. Run again to change them."""
    data = {
        "exmesh_python": str(_absolute(exmesh_python, "ExMeshPython")),
        "exmesh_root": str(_absolute(exmesh_root, "ExMeshRoot")),
        "work_dir": str(_absolute(
            work_dir or _SETTINGS.parent, "WorkDir")),
    }
    for key, value in (("triposr_python", triposr_python),
                       ("triposr_repo", triposr_repo),
                       ("hf_home", hf_home), ("u2net_home", u2net_home),
                       ("comfyui_python", comfyui_python),
                       ("comfyui_repo", comfyui_repo)):
        if value:
            data[key] = str(_absolute(value, key))
    _SETTINGS.parent.mkdir(parents=True, exist_ok=True)
    _SETTINGS.write_text(json.dumps(data, indent=2), encoding="utf-8")
    unreal.log(f"LOD v2 settings saved: {_SETTINGS}")
    return data


def _settings():
    if not _SETTINGS.is_file():
        raise RuntimeError("Configure paths first: configure_lod_v2(...)")
    data = json.loads(_SETTINGS.read_text(encoding="utf-8"))
    for key in ("exmesh_python", "exmesh_root", "work_dir"):
        if not data.get(key):
            raise RuntimeError(f"Missing LOD v2 setting: {key}")
    return data


_PLUGIN_ROOT = Path(__file__).resolve().parents[2]
# Downloaded by Setup/setup_pixal3d.bat into <ComfyUI>/models, after the conda env.
PIXAL3D_WEIGHTS = (
    "diffusion_models/pixal3d_int8_convrot.safetensors",
    "vae/trellis_2_shape_vae_bf16.safetensors",
    "vae/trellis_2_texture_vae_bf16.safetensors",
    "clip_vision/dino_v3_L_naf_fp32.safetensors",
    "background_removal/birefnet.safetensors",
    "geometry_estimation/moge_2_vitl_normal_fp16.safetensors",
)


def _pixal3d_paths(config):
    """(python, ComfyUI folder): settings comfyui_python / comfyui_repo, else the
    conda env "comfyui" and ThirdParty/ComfyUI, where Setup installs them."""
    import reconstruction_prepare

    python = Path(config.get("comfyui_python")
                  or reconstruction_prepare._find_conda_env_python("comfyui"))
    repo = Path(config.get("comfyui_repo") or _PLUGIN_ROOT / "ThirdParty" / "ComfyUI")
    return python, repo


def pixal3d_installed(config):
    """True when the ComfyUI env, ComfyUI and every Pixal3D weight are present."""
    python, repo = _pixal3d_paths(config)
    return (_exists(python) and (repo / "main.py").is_file()
            and all(_exists(repo / "models" / name) for name in PIXAL3D_WEIGHTS))


def _quick_generator(config):
    """Generator for quick mode: ("PIXAL3D" | "TRIPOSR", python, repo).

    Pixal3D runs through ComfyUI, installed by Tools > Reconstruction Bridge Setup
    (Setup/setup_pixal3d.bat). Without it the quick mode falls back to TripoSR.
    settings.json "quick_generator": "pixal3d" or "triposr" forces one of them.
    """
    choice = str(config.get("quick_generator", "auto")).lower()
    if choice != "triposr":
        python, repo = _pixal3d_paths(config)
        script = Path(config["exmesh_root"]) / "quick_generation" / "comfyui_generate.py"
        if pixal3d_installed(config) and _exists(script):
            return "PIXAL3D", python, repo
        if choice == "pixal3d":
            raise RuntimeError(f"Pixal3D is not fully installed (python {python}, ComfyUI {repo}). "
                               "Run Tools > Reconstruction Bridge Setup...")
        unreal.log_warning("Quick mode: Pixal3D is not installed (Tools > Reconstruction Bridge "
                           "Setup...), using TripoSR")
    for key in ("triposr_python", "triposr_repo"):
        if not config.get(key):
            raise RuntimeError(f"Configure {key} for quick mode, or install Pixal3D "
                               "with Tools > Reconstruction Bridge Setup...")
    if not Path(config["triposr_repo"]).is_dir():
        raise FileNotFoundError(config["triposr_repo"])
    return "TRIPOSR", Path(config["triposr_python"]), Path(config["triposr_repo"])


# ---------------------------------------------------------------------------
# ExMesh Stage-II (frozen EXP06 T1 backend in ThirdParty/ExMeshStage2):
# simplified LOD + original multi-view -> Albedo / Roughness / Environment.
# settings.json keys (all optional):
#   "stage2": "auto" (default) | "on" | "off"
#   "stage2_root":   backend folder   (default ThirdParty/ExMeshStage2)
#   "stage2_python": python.exe with CUDA torch + nvdiffrast + numpy + Pillow
#                    (default: exmesh_python, which is torch cu128 on RTX 50)
#   "stage2_skylight": true -> point a SkyLight in the level at the result
# ---------------------------------------------------------------------------
STAGE2_ADAPTER = Path(__file__).resolve().with_name("stage2_external.py")
STAGE2_OUTPUTS = ("albedo.png", "roughness.png", "environment_linear.npy", "result.json")
# Stage-II world (COLMAP, right-handed) -> OBJ file written for Unreal -> Unreal
# world. The Unreal OBJ import flips Y (right- to left-handed).
_OBJ_TO_UE = ((1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0))


def _stage2_paths(config):
    root = Path(config.get("stage2_root") or _PLUGIN_ROOT / "ThirdParty" / "ExMeshStage2")
    python = Path(config.get("stage2_python") or config["exmesh_python"])
    return python, root


def stage2_installed(config):
    python, root = _stage2_paths(config)
    return _exists(python) and (root / "run.py").is_file() and STAGE2_ADAPTER.is_file()


def _stage2_mode(config, requested):
    """"on" | "auto" | "off" from the argument, else settings.json."""
    if requested is None or str(requested).strip() == "":
        requested = config.get("stage2", "auto")
    if isinstance(requested, bool):
        return "on" if requested else "off"
    mode = str(requested).strip().lower()
    if mode not in ("on", "auto", "off"):
        raise ValueError('stage2 must be "on", "auto" or "off"')
    return mode


def _exists(path):
    path = Path(path)
    return path.is_file() and path.stat().st_size > 0


def _files(*paths):
    return all(_exists(p) for p in paths)


def _triple(obj):
    obj = Path(obj)
    return (obj, obj.with_suffix(".mtl"),
            obj.with_name(obj.stem + "_texture.png"))


def _fingerprint(*paths):
    digest = hashlib.sha256()
    for path in paths:
        path = Path(path)
        stat = path.stat()
        digest.update(str(path.resolve()).encode("utf-8"))
        digest.update(f"{stat.st_size}:{stat.st_mtime_ns}".encode("ascii"))
    return digest.hexdigest()[:20]


def _save_state():
    if _job is None:
        return
    public = {k: v for k, v in _job.items()
              if k not in ("process", "lines", "queue", "steps", "log_handle")}
    _STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    _STATE_FILE.write_text(json.dumps(public, indent=2, ensure_ascii=False),
                           encoding="utf-8")


def get_lod_v2_status(show_dialog=False):
    state = ({k: v for k, v in _job.items()
              if k in ("stage", "mode", "output_dir", "asset_path", "error",
                       "environment_asset", "stage2_skipped")}
             if _job else json.loads(_STATE_FILE.read_text(encoding="utf-8"))
             if _STATE_FILE.is_file() else {"stage": "NOT_STARTED"})
    if show_dialog:
        tail = "\n".join(list(_job["lines"])[-15:]) if _job else ""
        unreal.EditorDialog.show_message(
            "LOD v2 Status",
            f"Stage: {state.get('stage')}\n{state.get('error', '')}\n\n{tail}",
            unreal.AppMsgType.OK)
    return state


def _stop_tick():
    global _tick_handle
    if _tick_handle is not None:
        unreal.unregister_slate_post_tick_callback(_tick_handle)
        _tick_handle = None


def _finish(stage, error=None):
    _job["stage"] = stage
    _job["error"] = error
    _save_state()
    _stop_tick()
    if error:
        unreal.log_error(f"LOD v2 {stage}: {error}")
        detail = "\n".join(list(_job["lines"])[-20:])
        unreal.EditorDialog.show_message("LOD v2 Failed",
                                         f"{error}\n\n{detail}",
                                         unreal.AppMsgType.OK)
    else:
        unreal.log(f"LOD v2 complete: {_job['asset_path']}")
        unreal.EditorDialog.show_message("LOD v2 Complete",
                                         _job["asset_path"], unreal.AppMsgType.OK)


def cancel_lod_v2():
    if _job is None or _job.get("stage") in ("COMPLETE", "FAILED", "CANCELLED"):
        return False
    proc = _job.get("process")
    if proc and proc.poll() is None:
        proc.terminate()
    log = _job.get("log_handle")
    if log and not log.closed:
        log.flush()
        log.close()
    _finish("CANCELLED")
    return True


def _reader(process, events):
    try:
        for line in iter(process.stdout.readline, ""):
            events.put(line.rstrip("\r\n"))
    except (OSError, ValueError) as error:
        events.put(f"[reader] {error}")
    finally:
        if process.stdout:
            process.stdout.close()


def _run_step(step):
    config = _job["config"]
    root = Path(config["exmesh_root"])
    script = root / step["script"]
    if step["stage"] in ("TRIPOSR", "PIXAL3D"):
        python = Path(config.get("generator_python") or config["triposr_python"])
    elif step["stage"].startswith("STAGE2"):
        python = _stage2_paths(config)[0]
    else:
        python = Path(config["exmesh_python"])
    for path in (script, python):
        if not _exists(path):
            raise FileNotFoundError(path)
    if step["stage"] == "STAGE2":
        # run.py creates its output folder itself and refuses an existing one.
        if Path(step["output_dir"]).exists():
            raise FileExistsError(f"Stage-II output already exists: {step['output_dir']}")
    else:
        for path in step["outputs"]:
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.unlink(missing_ok=True)
    if step["stage"] == "PPQ":
        Path(str(step["outputs"][0])).with_suffix(".json").unlink(missing_ok=True)
    command = [str(python), "-u", str(script), *step["args"]]
    env = os.environ.copy()
    if step["stage"] == "TRIPOSR":
        for setting, name in (("hf_home", "HF_HOME"),
                              ("u2net_home", "U2NET_HOME")):
            if config.get(setting):
                env[name] = config[setting]
    if step["stage"] == "PIXAL3D":
        # Another Python of the same version can leave packages in the shared user site.
        env["PYTHONNOUSERSITE"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONHOME", None)
    if step["stage"].startswith("STAGE2"):
        env["PYTHONIOENCODING"] = "utf-8"
        env.pop("PYTHONPATH", None)
    _job["stage"] = step["stage"]
    _job["step"] = step["name"]
    _job["log_path"] = str(Path(_job["output_dir"]) /
                           (step["name"] + ".log"))
    _job["log_handle"] = open(_job["log_path"], "w", encoding="utf-8")
    try:
        _job["process"] = subprocess.Popen(
            command, cwd=str(step.get("cwd") or root), stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, encoding="utf-8",
            errors="replace", bufsize=1, env=env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except Exception:
        _job["log_handle"].close()
        raise
    _job["queue"] = queue.Queue()
    threading.Thread(target=_reader, args=(_job["process"], _job["queue"]),
                     daemon=True).start()
    _job["started_step_at"] = time.monotonic()
    _save_state()
    unreal.log(f"LOD v2 {step['name']} started (PID {_job['process'].pid})")


def _tick(_delta):
    if _job is None or _job.get("stage") in ("FAILED", "COMPLETE", "CANCELLED", "IMPORT"):
        return
    try:
        events = _job.get("queue")
        while events:
            try:
                line = events.get_nowait()
            except queue.Empty:
                break
            _job["lines"].append(line)
            _job["log_handle"].write(line + "\n")
            if _job["stage"] == "STAGE2" and line.startswith('{"event": "progress"'):
                _stage2_progress(line)
                continue
            unreal.log(f"LOD v2 [{_job['step']}] {line}")
        if not _job["log_handle"].closed:
            _job["log_handle"].flush()
        process = _job["process"]
        code = process.poll()
        if code is None or not events.empty():
            return
        _job["log_handle"].close()
        step = _job["steps"][_job["index"]]
        try:
            if code != 0 or not _files(*step["outputs"]):
                missing = [str(p) for p in step["outputs"] if not _exists(p)]
                raise RuntimeError(f"{step['name']} exit={code}; missing={missing}")
            if step["stage"] == "STAGE2":
                result = json.loads(Path(step["output_dir"], "result.json")
                                    .read_text(encoding="utf-8"))
                if result.get("status") != "success":
                    raise RuntimeError(f"{step['name']}: {result.get('error')}")
            if step["stage"] == "STAGE2_PREP":
                report = json.loads(Path(step["outputs"][0]).read_text(encoding="utf-8"))
                if report.get("status") != "ready":
                    _drop_stage2_steps(step["lod"], report.get("reason", "skipped"))
        except Exception as error:
            if not step.get("optional"):
                raise
            unreal.log_warning(f"LOD v2 {step['name']} failed, continuing without "
                               f"Stage-II for LOD{step['lod']}: {error}")
            _drop_stage2_steps(step["lod"], str(error))
        _job["index"] += 1
        if _job["index"] == len(_job["steps"]):
            _job["stage"] = "IMPORT"
            _save_state()
            _import_meshes()
            _finish("COMPLETE")
        else:
            _run_step(_job["steps"][_job["index"]])
    except Exception as error:
        _finish("FAILED", str(error))


def _stage2_progress(line):
    try:
        event = json.loads(line)
    except ValueError:
        return
    stage = event.get("stage", "")
    if stage == "training":
        text = f"Stage-II material {event.get('training_percent', 0):.0f}%"
        unreal.log(f"LOD v2 [{_job['step']}] training "
                   f"{event.get('completed_iterations')}/{event.get('total_iterations')}")
    else:
        text = f"Stage-II material - {stage}"
        unreal.log(f"LOD v2 [{_job['step']}] {stage}")
    try:
        bridge._update_status_widgets(text)
    except Exception:
        pass


def _drop_stage2_steps(lod, reason):
    """Remove the remaining Stage-II steps of one LOD (it keeps the baked texture)."""
    later = _job["steps"][_job["index"] + 1:]
    kept = [s for s in later if not (s["stage"].startswith("STAGE2") and s.get("lod") == lod)]
    _job["steps"][_job["index"] + 1:] = kept
    _job.setdefault("stage2_skipped", {})[str(lod)] = reason
    unreal.log_warning(f"LOD v2: Stage-II skipped for LOD{lod}: {reason}")
    _save_state()


def _add_step(steps, stage, name, script, args, outputs, **extra):
    steps.append(dict(stage=stage, name=name, script=str(script),
                      args=[str(a) for a in args],
                      outputs=[str(p) for p in outputs], **extra))


def _environment_rotation(ue_transform):
    """Row-major 3x3: Stage-II world direction -> Unreal world direction."""
    rows = (ue_transform or {}).get("R") or ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    return [sum(_OBJ_TO_UE[i][k] * float(rows[k][j]) for k in range(3))
            for i in range(3) for j in range(3)]


def _add_stage2_steps(steps, config, work, dataset, results, ue_transform, optional):
    python, root = _stage2_paths(config)
    for lod, (obj, texture) in enumerate(results, 1):
        folder = work / f"stage2_lod{lod}"
        report = folder / "input.json"
        prep_args = ["prepare", "--dataset", dataset, "--mesh", obj, "--texture", texture,
                     "--output", folder / "input", "--report", report]
        if optional:
            prep_args.append("--skip-if-unsupported")
        _add_step(steps, "STAGE2_PREP", f"lod{lod}_stage2_prepare", STAGE2_ADAPTER,
                  prep_args, [report], lod=lod, optional=optional)
        output = folder / "output"
        _add_step(steps, "STAGE2", f"lod{lod}_stage2", root / "run.py",
                  ["--input", folder / "input", "--output", output],
                  [output / name for name in STAGE2_OUTPUTS],
                  lod=lod, optional=optional, cwd=str(root), output_dir=str(output))
        if lod == 1:
            hdr = folder / "environment_ue.hdr"
            _add_step(steps, "STAGE2_ENV", f"lod{lod}_stage2_environment", STAGE2_ADAPTER,
                      ["environment", "--npy", output / "environment_linear.npy",
                       "--output", hdr, "--rotation", *_environment_rotation(ue_transform)],
                      [hdr], lod=lod, optional=True)


def _start(mode, source, ratios, screen_sizes, refine_mode, scale, height=None,
           ue_transform=None, stage2=None, dataset=None):
    global _job, _tick_handle
    if _job and _job.get("stage") not in ("COMPLETE", "FAILED", "CANCELLED"):
        raise RuntimeError("An LOD v2 job is already running")
    legacy = getattr(bridge, "_auto_lod_pipeline", None)
    if legacy and legacy.get("stage") in ("EXMESH", "WILDMESH", "IMPORTING"):
        active = legacy.get("process")
        if active is None or active.poll() is None:
            raise RuntimeError("Finish the existing Auto LOD job before starting v2")
    config = _settings()
    root = _absolute(config["exmesh_root"], "ExMeshRoot")
    python = _absolute(config["exmesh_python"], "ExMeshPython")
    if not root.is_dir() or not _exists(python):
        raise FileNotFoundError("ExMeshRoot or ExMeshPython is missing")
    ratios = [float(r) for r in ratios]
    if not ratios or any(not 0.0 < r <= 1.0 for r in ratios):
        raise ValueError("Ratios must be between 0 and 1")
    screen_sizes = [float(s) for s in screen_sizes]
    if (len(screen_sizes) != len(ratios) + 1
            or screen_sizes[0] != 1.0
            or any(not 0 < s < 1 for s in screen_sizes[1:])
            or any(a <= b for a, b in zip(screen_sizes, screen_sizes[1:]))):
        raise ValueError("Screen sizes must be decreasing: [1.0, ...]")
    if refine_mode not in ("off", "tex", "full"):
        raise ValueError("Refine mode: off, tex, or full")
    if float(scale) <= 0:
        raise ValueError("Scale must be positive")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    work = _absolute(config["work_dir"], "WorkDir") / f"{mode}_{stamp}"
    work.mkdir(parents=True, exist_ok=False)
    steps = []
    if mode == "accurate":
        # Keep the exact exported file for PPQ, simplification, and refinement.
        original_obj, original_texture, model = source
        model = _absolute(model, "model_dir")
        original_obj = _absolute(original_obj, "original_obj")
        original_texture = _absolute(original_texture, "original_texture")
        cameras = model / "cameras.json"
        if not _files(original_obj, original_texture):
            iteration = int(original_obj.stem.rsplit("_", 1)[-1])
            _add_step(
                steps, "EXPORT", "export_original",
                "scripts/export_obj.py",
                ["--model_path", model,
                 "--iteration", iteration,
                 "--output_dir", model / "export"],
                [original_obj, original_obj.with_suffix(".mtl"),
                 original_texture],
            )
    else:
        photo = _absolute(source, "photo")
        if not _exists(photo):
            raise FileNotFoundError(photo)
        stage, generator_python, generator_repo = _quick_generator(config)
        config = dict(config, generator_python=str(generator_python))
        original_obj = work / "quick" / "mesh.obj"
        original_texture = work / "quick" / "mesh_texture.png"
        complete = original_obj.with_suffix(".complete.json")
        args = ["--repo", generator_repo, "--image", photo,
                "--output", original_obj, "--up", "z"]
        if height is not None:
            if float(height) <= 0:
                raise ValueError("Height must be positive")
            args += ["--height", height]
        if stage == "PIXAL3D":
            # about as many faces as TripoSR, so simplification and refinement stay quick
            args += ["--faces", 100000]
        script = ("quick_generation/comfyui_generate.py" if stage == "PIXAL3D"
                  else "quick_generation/triposr_generate.py")
        _add_step(steps, stage, stage.lower(), script, args, [complete])
        unreal.log(f"Quick mode generator: {stage.lower()}")
        cameras = None
    if mode == "accurate" and _exists(cameras):
        if _files(original_obj, original_texture):
            fingerprint = _fingerprint(original_obj, original_texture, cameras)
            energy = work.parent / "cache" / "ppq" / f"{fingerprint}.npy"
        else:
            energy = work / "photometric_energy.npy"
        energy.parent.mkdir(parents=True, exist_ok=True)
        if not _files(energy, energy.with_suffix(".json")):
            _add_step(steps, "PPQ", "ppq",
                      "simplification/photometric_quadric_weights.py",
                      ["--mesh", original_obj, "--texture", original_texture,
                       "--cameras", cameras, "--output", energy],
                      [energy, energy.with_suffix(".json")])
        method = "photometric"
    else:
        if mode == "accurate":
            unreal.log_warning("cameras.json missing: using Wild LOD")
        method = "wild"
        energy = None
    results = []
    for i, ratio in enumerate(ratios, 1):
        lod = work / f"lod{i}.obj"
        args = ["--input", original_obj, "--texture", original_texture,
                "--output", lod, "--ratio", ratio, "--method", method]
        if energy is not None:
            args += ["--face_energy", energy]
        _add_step(steps, "SIMPLIFY", f"lod{i}_simplify",
                  "simplification/wild_simplify_xatlas_verified.py", args,
                  [*_triple(lod), lod.with_suffix(".statistics.json"),
                   lod.with_suffix(".input_topology.json")])
        if refine_mode == "off":
            results.append((lod, lod.with_name(lod.stem + "_texture.png")))
        else:
            refined = work / f"lod{i}_refined.obj"
            _add_step(steps, "REFINE", f"lod{i}_refine",
                      "simplification/appearance_refine.py",
                      ["--reference", original_obj, "--reference_texture", original_texture,
                       "--input", lod, "--input_texture", lod.with_name(lod.stem + "_texture.png"),
                       "--output", refined, "--mode", refine_mode],
                      [refined.with_suffix(".complete.json")])
            results.append((refined, refined.with_name(refined.stem + "_texture.png")))
    # Stage-II needs the original multi-view capture, so only the accurate mode.
    stage2_mode = _stage2_mode(config, stage2)
    use_stage2 = False
    if stage2_mode != "off":
        problem = None
        if mode != "accurate":
            problem = "quick mode has no multi-view capture"
        elif not dataset or not (Path(dataset) / "sparse" / "0").is_dir():
            problem = f"dataset with sparse/0 not given ({dataset})"
        elif not stage2_installed(config):
            problem = "backend or Python not found: " + " / ".join(map(str, _stage2_paths(config)))
        if problem is None:
            use_stage2 = True
            _add_stage2_steps(steps, config, work, _absolute(dataset, "dataset"), results,
                              ue_transform, optional=(stage2_mode == "auto"))
        elif stage2_mode == "on" and mode == "accurate":
            raise RuntimeError(f"Stage-II requested but {problem}")
        elif mode == "accurate":
            unreal.log_warning(f"LOD v2: Stage-II material skipped: {problem}")
    from collections import deque
    _job = dict(stage="STARTING", mode=mode, output_dir=str(work),
                original_obj=str(original_obj), original_texture=str(original_texture),
                results=[(str(o), str(t)) for o, t in results],
                ratios=ratios, screen_sizes=screen_sizes, scale=float(scale),
                ue_transform=ue_transform, stage2=use_stage2, dataset=str(dataset or ""),
                config=config, steps=steps, index=0, lines=deque(maxlen=50))
    _save_state()
    try:
        _run_step(steps[0])
        _tick_handle = unreal.register_slate_post_tick_callback(_tick)
    except Exception as error:
        _finish("FAILED", str(error))
        raise
    return str(work)


def _dataset_from_model(model):
    """The -s dataset of an ExMesh run (cfg_args), or None."""
    import re

    try:
        text = (Path(model) / "cfg_args").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    match = re.search(r"source_path=(['\"])(.*?)\1", text)
    return match.group(2).replace("\\\\", "\\") if match else None


def latest_exmesh_run(iteration=100):
    """Newest ExMesh run folder under the bridge OUTPUT_ROOT with an exported
    mesh_iter_<iteration>.obj/.png (Run ExMesh, then Import Latest Mesh)."""
    root = Path(bridge.OUTPUT_ROOT)
    name = f"mesh_iter_{int(iteration)}"
    runs = [d for d in root.glob("*") if d.is_dir()
            and _files(d / "export" / f"{name}.obj", d / "export" / f"{name}.png")]
    if not runs:
        raise FileNotFoundError(
            f"No ExMesh run with export/{name}.obj in {root}. Run ExMesh and export "
            "first, or give model_dir.")
    return str(max(runs, key=lambda d: (d / "export" / f"{name}.obj").stat().st_mtime))


def _checkpoint_iterations(model):
    """Iterations with a saved ExMesh checkpoint (point_cloud/iteration_<n>)."""
    found = []
    for path in (Path(model) / "point_cloud").glob("iteration_*"):
        suffix = path.name.rsplit("_", 1)[-1]
        if suffix.isdigit() and (path / "model_state_dict.pt").is_file():
            found.append(int(suffix))
    return sorted(found)


def latest_trained_exmesh_run():
    """(run folder, last checkpoint iteration) of the newest trained ExMesh run
    under the bridge OUTPUT_ROOT. The OBJ export is done by the LOD job if missing."""
    root = Path(bridge.OUTPUT_ROOT)
    runs = []
    for run in root.glob("*"):
        iterations = _checkpoint_iterations(run) if run.is_dir() else []
        if iterations:
            checkpoint = run / "point_cloud" / f"iteration_{iterations[-1]}"
            runs.append((checkpoint.stat().st_mtime, run, iterations[-1]))
    if not runs:
        raise FileNotFoundError(f"No trained ExMesh run in {root}. Run ExMesh first, "
                                "or give model_dir.")
    _mtime, run, iteration = max(runs)
    return str(run), iteration


def start_accurate_lod_v2(model_dir="", iteration=None, ratios=(0.5, 0.25, 0.1),
                          screen_sizes=(1.0, 0.35, 0.15, 0.05),
                          refine_mode="full", scale=100.0, ue_transform=None,
                          stage2=None, dataset=None):
    """Use an existing ExMesh run after train.py and export_obj.py complete.

    ue_transform: optional {"R", "t", "s"} from
    reconstruction_bridge._compute_ue_transform (up/ground/height alignment);
    when given it replaces the plain scale for the Unreal copies.
    stage2: "auto" | "on" | "off" | None (settings.json "stage2", default auto):
    run ExMesh Stage-II on every simplified LOD for Albedo/Roughness/Environment.
    dataset: the ExMesh dataset (default: source_path of the run's cfg_args).
    model_dir "" / None: the newest trained run in the bridge output folder, or
    with an iteration given, the newest run with export/mesh_iter_<iteration>.obj
    (so the widget needs no fixed path).
    iteration None: the last checkpoint of the run.
    """
    if not str(model_dir or "").strip():
        if iteration is None:
            model_dir, iteration = latest_trained_exmesh_run()
        else:
            model_dir = latest_exmesh_run(iteration)
        unreal.log(f"LOD v2: using latest ExMesh run {model_dir} (iteration {iteration})")
    model = _absolute(model_dir, "model_dir")
    if iteration is None:
        iterations = _checkpoint_iterations(model)
        if not iterations:
            raise FileNotFoundError(f"No ExMesh checkpoint in {model / 'point_cloud'}")
        iteration = iterations[-1]
    export = model / "export"
    original = export / f"mesh_iter_{int(iteration)}.obj"
    texture = export / f"mesh_iter_{int(iteration)}.png"
    #if not _files(original, texture):
        #raise FileNotFoundError(f"Export original OBJ/PNG first: {original}")
    return _start("accurate", (original, texture, model), ratios, screen_sizes,
                  refine_mode, scale, ue_transform=ue_transform, stage2=stage2,
                  dataset=dataset or _dataset_from_model(model))


def start_quick_lod_v2(photo, height_cm=100, ratios=(0.1,),
                       screen_sizes=(1.0, 0.35), refine_mode="full"):
    return _start("quick", photo, ratios, screen_sizes, refine_mode, 1.0,
                  height=height_cm)


def _import_meshes():
    state = _job
    original = Path(state["original_obj"])
    texture = Path(state["original_texture"])
    if not _files(original, texture):
        raise FileNotFoundError("Original OBJ/texture missing during import")
    for obj_text, tex_text in state["results"]:
        if not _files(*_triple(obj_text), tex_text):
            raise FileNotFoundError(f"LOD triple incomplete: {obj_text}")
    tag = Path(state["output_dir"]).name
    folder = "/Game/ReconstructionBridge/AutoLOD"
    scale = state["scale"]

    def import_pair(obj, tex, name, stage2_output=None):
        if state.get("ue_transform"):
            scaled = bridge._create_transformed_obj_for_unreal(Path(obj), state["ue_transform"])
        else:
            scaled = bridge._create_scaled_obj_for_unreal(Path(obj), scale=scale)
        # This makes a copy for UE; PPQ/refine always receive the untouched export OBJ.
        mesh_asset = next((x for x in bridge._import_external_asset(
            Path(scaled), folder, "SM_" + name) if isinstance(x, unreal.StaticMesh)), None)
        if not mesh_asset:
            raise RuntimeError(f"Unreal import failed: {name}")
        if stage2_output is not None:
            # Same mesh/UV as the baked LOD; only the material changes.
            _create_stage2_material(mesh_asset, stage2_output, folder, name)
            return mesh_asset
        tex_asset = next((x for x in bridge._import_external_asset(
            Path(tex), folder, "T_" + name) if isinstance(x, unreal.Texture2D)), None)
        if not tex_asset:
            raise RuntimeError(f"Unreal import failed: T_{name}")
        bridge.create_material_for_selected_wildmesh(mesh_asset, tex_asset)
        return mesh_asset

    base = import_pair(original, texture, tag)
    subsystem = unreal.get_editor_subsystem(unreal.StaticMeshEditorSubsystem)
    for index, (obj, tex) in enumerate(state["results"], 1):
        source = import_pair(Path(obj), Path(tex), f"{tag}_LOD{index}",
                             _stage2_output(state, index))
        if subsystem.set_lod_from_static_mesh(base, index, source, 0, False) < 0:
            raise RuntimeError(f"Could not create LOD{index}")
    if not subsystem.set_lod_screen_sizes(base, state["screen_sizes"]):
        raise RuntimeError("Could not set LOD screen sizes")
    count = subsystem.get_lod_count(base)
    if count != len(state["results"]) + 1:
        raise RuntimeError(f"Unexpected LOD count: {count}")
    state["asset_path"] = base.get_path_name()
    _import_stage2_environment(state, folder, tag)
    for asset in unreal.EditorAssetLibrary.list_assets(folder, recursive=False,
                                                       include_folder=False):
        if tag in asset and not unreal.EditorAssetLibrary.save_asset(asset):
            raise RuntimeError(f"Could not save: {asset}")
    unreal.EditorAssetLibrary.sync_browser_to_objects([state["asset_path"]])
    _save_state()


# ---------------------------------------------------------------------------
# Stage-II import (INTEGRATION.md "Output / Color Space / Unreal Material")
# ---------------------------------------------------------------------------

def _stage2_output(state, lod):
    """Output folder of a successful Stage-II run for this LOD, else None.

    Imported only when result.json says success and every required file
    exists (the step already checked exit code 0)."""
    if not state.get("stage2") or str(lod) in state.get("stage2_skipped", {}):
        return None
    output = Path(state["output_dir"]) / f"stage2_lod{lod}" / "output"
    try:
        result = json.loads((output / "result.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if result.get("status") != "success" or not _files(*(output / n for n in STAGE2_OUTPUTS)):
        return None
    return output


def _import_texture(path, name, folder, srgb, compression=None):
    texture = next((x for x in bridge._import_external_asset(Path(path), folder, name)
                    if isinstance(x, unreal.Texture2D)), None)
    if texture is None:
        raise RuntimeError(f"Unreal import failed: {name}")
    texture.set_editor_property("srgb", srgb)
    if compression is not None:
        texture.set_editor_property("compression_settings", compression)
    unreal.EditorAssetLibrary.save_loaded_asset(texture)
    return texture


def _create_stage2_material(mesh, output, folder, name):
    """Albedo (sRGB) -> Base Color, Roughness (linear, R) -> Roughness,
    Metallic 0, Specular 0.5, Normal empty. Environment is never baked in."""
    lib = unreal.MaterialEditingLibrary
    albedo = _import_texture(output / "albedo.png", f"T_{name}_Albedo", folder, True)
    roughness = _import_texture(output / "roughness.png", f"T_{name}_Roughness", folder,
                                False, unreal.TextureCompressionSettings.TC_MASKS)
    path = f"{folder}/M_{name}_Stage2"
    material = unreal.EditorAssetLibrary.load_asset(path)
    if material is None:
        material = unreal.AssetToolsHelpers.get_asset_tools().create_asset(
            f"M_{name}_Stage2", folder, unreal.Material, unreal.MaterialFactoryNew())
    else:
        lib.delete_all_material_expressions(material)

    def sample(texture, sampler, y):
        node = lib.create_material_expression(material, unreal.MaterialExpressionTextureSample,
                                              -400, y)
        node.set_editor_property("texture", texture)
        node.set_editor_property("sampler_type", sampler)
        return node

    lib.connect_material_property(sample(albedo, unreal.MaterialSamplerType.SAMPLERTYPE_COLOR, 0),
                                  "RGB", unreal.MaterialProperty.MP_BASE_COLOR)
    lib.connect_material_property(sample(roughness, unreal.MaterialSamplerType.SAMPLERTYPE_MASKS, 250),
                                  "R", unreal.MaterialProperty.MP_ROUGHNESS)
    for value, prop, y in ((0.0, unreal.MaterialProperty.MP_METALLIC, 500),
                           (0.5, unreal.MaterialProperty.MP_SPECULAR, 600)):
        constant = lib.create_material_expression(material, unreal.MaterialExpressionConstant,
                                                  -200, y)
        constant.set_editor_property("r", value)
        lib.connect_material_property(constant, "", prop)
    lib.recompile_material(material)
    mesh.set_material(0, material)
    unreal.EditorAssetLibrary.save_loaded_asset(material)
    unreal.EditorAssetLibrary.save_loaded_asset(mesh)
    unreal.log(f"Stage-II material: {material.get_path_name()}")
    return material


def _import_stage2_environment(state, folder, tag):
    """LOD1's environment as an HDR TextureCube (not wired into any material)."""
    hdr = Path(state["output_dir"]) / "stage2_lod1" / "environment_ue.hdr"
    if _stage2_output(state, 1) is None or not _exists(hdr):
        return None
    cube = next((x for x in bridge._import_external_asset(hdr, folder, f"HDR_{tag}_Stage2Env")
                 if isinstance(x, unreal.TextureCube)), None)
    if cube is None:
        unreal.log_warning(f"Stage-II environment import failed: {hdr}")
        return None
    state["environment_asset"] = cube.get_path_name()
    unreal.log(f"Stage-II environment cubemap: {state['environment_asset']}")
    if state["config"].get("stage2_skylight"):
        apply_stage2_skylight(cube)
    return cube


def apply_stage2_skylight(cubemap=None):
    """Point a SkyLight of the current level at a Stage-II environment cubemap
    (default: the latest job's). Spawns one if the level has none.
    Up is aligned; rotate with the SkyLight's Source Cubemap Angle if needed."""
    if cubemap is None:
        state = _job or (json.loads(_STATE_FILE.read_text(encoding="utf-8"))
                         if _STATE_FILE.is_file() else {})
        path = state.get("environment_asset")
        if not path:
            raise RuntimeError("No Stage-II environment cubemap in the latest LOD v2 job")
        cubemap = unreal.EditorAssetLibrary.load_asset(path)
    elif isinstance(cubemap, str):
        cubemap = unreal.EditorAssetLibrary.load_asset(cubemap)
    actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    sky = next((a for a in actors.get_all_level_actors() if isinstance(a, unreal.SkyLight)), None)
    if sky is None:
        sky = actors.spawn_actor_from_class(unreal.SkyLight, unreal.Vector(0, 0, 0))
    component = sky.get_editor_property("light_component")
    component.set_editor_property("source_type", unreal.SkyLightSourceType.SLS_SPECIFIED_CUBEMAP)
    component.set_editor_property("cubemap", cubemap)
    component.recapture_sky()
    unreal.log(f"SkyLight {sky.get_actor_label()} uses {cubemap.get_path_name()}")
    return sky

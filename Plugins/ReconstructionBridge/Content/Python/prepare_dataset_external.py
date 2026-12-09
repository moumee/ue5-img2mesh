"""Turn a video or a folder of photos into an ExMesh-ready dataset.

Runs OUTSIDE Unreal, in the "rb_prep" conda env (see Setup/setup_exmesh_env.bat).

    <out>/
      input/                 extracted RGB frames (COLMAP input)
      distorted/             COLMAP work folder (database + raw sparse models)
      images/                undistorted RGBA frames (alpha = object mask)
      mask/                  object masks (white = object)
      sparse/0/              undistorted PINHOLE COLMAP model
      mono_priors/da3/       Depth Anything 3 depth per image (*.npz)
      mesh.ply               ExMesh initial mesh (PGSR, or the visual hull as fallback)
      prepared.json          marker written when every step succeeded

Steps (all run by default, each can be selected with --steps):
  frames  video/photos -> input/
  colmap  COLMAP SfM + undistortion -> images/, sparse/0/
  mask    rembg object masks -> mask/, alpha channel of images/
          (mask logic from video2multiview/multiview_dataset_generator.py,
           but kept full-frame: cropping per image would break the cameras)
  init    ExMesh initial mesh -> mesh.ply. Without it ExMesh starts from a unit
          sphere at the origin, which only works for normalized datasets such as DTU.
          --init pgsr (default): PGSR 5000 iterations + masked TSDF fusion, the
            initialization the ExMesh authors recommend. Runs in the "exmesh" env.
          --init hull: visual hull from masks + cameras. Also used when PGSR fails.
  da3     Depth Anything 3 (pose-conditioned) -> mono_priors/da3/

Progress lines start with "[RB] " so the Unreal side can show them.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm"}
ALL_STEPS = ("frames", "colmap", "mask", "init", "da3")
MARKER_NAME = "prepared.json"
MARKER_VERSION = 4  # v3: DA3-BASE + CUDA masks, v4: PGSR initial mesh
PLUGIN_ROOT = Path(__file__).resolve().parents[2]
PGSR_DIR = PLUGIN_ROOT / "ThirdParty" / "ExMesh" / "PGSR"


def log(message):
    print(f"[RB] {message}", flush=True)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", "-i", required=True, help="video file or photo folder")
    parser.add_argument("--out", "-o", required=True, help="dataset folder to create")
    parser.add_argument("--steps", default=",".join(ALL_STEPS),
                        help="comma separated subset of: " + ",".join(ALL_STEPS))
    parser.add_argument("--num", "-n", type=int, default=None,
                        help="frames to sample (video default 120, folder default: all)")
    parser.add_argument("--max-size", type=int, default=1600,
                        help="longest image side after extraction (0 = keep)")
    # COLMAP
    parser.add_argument("--colmap", default=os.environ.get("COLMAP_EXE", ""),
                        help="COLMAP executable (COLMAP.bat / colmap.exe)")
    parser.add_argument("--camera", default="OPENCV", help="COLMAP camera model")
    parser.add_argument("--background-features", action="store_true",
                        help="COLMAP: match features on the whole images, not only on the object")
    parser.add_argument("--matcher", default="auto", choices=("auto", "exhaustive", "sequential"),
                        help="auto = exhaustive up to 200 images, sequential above")
    parser.add_argument("--sift-peak", type=float, default=0.002,
                        help="SIFT peak threshold (COLMAP default 0.00667; lower = more features "
                             "on low-texture objects)")
    parser.add_argument("--no-gpu", action="store_true", help="COLMAP SIFT on CPU")
    # mask
    parser.add_argument("--mask-model", default="birefnet-general-lite", help="rembg model name")
    parser.add_argument("--erode", type=int, default=2, help="mask erosion in pixels")
    # init
    parser.add_argument("--init", default="pgsr", choices=("pgsr", "hull"),
                        help="initial mesh method (pgsr falls back to hull when it fails)")
    parser.add_argument("--exmesh-python", default=os.environ.get("EXMESH_PYTHON", ""),
                        help="python.exe of the exmesh env (default: <conda>/envs/exmesh next to this env)")
    parser.add_argument("--pgsr-iters", type=int, default=5000, help="PGSR training iterations")
    parser.add_argument("--pgsr-res", type=int, default=1,
                        help="PGSR image downscale factor (1 = the prepared images, at most --max-size)")
    parser.add_argument("--pgsr-voxel", type=float, default=0.008,
                        help="TSDF voxel size, relative to the padded object half size")
    parser.add_argument("--pgsr-faces", type=int, default=100000, help="max faces of the PGSR mesh")
    parser.add_argument("--keep-pgsr", action="store_true", help="keep the PGSR work folder")
    parser.add_argument("--hull-res", type=int, default=160, help="voxel grid resolution")
    parser.add_argument("--hull-faces", type=int, default=30000, help="target face count")
    # DA3
    parser.add_argument("--da3-model", default="depth-anything/DA3-BASE",
                        help="DA3-BASE / DA3-SMALL are Apache-2.0; LARGE/GIANT are CC BY-NC")
    parser.add_argument("--da3-chunk", type=int, default=16, help="views per DA3 forward pass")
    parser.add_argument("--da3-res", type=int, default=504, help="DA3 processing resolution")
    return parser.parse_args()


# -----------------------------------------------------------------------------
# frames  (sampling logic from video2multiview)
# -----------------------------------------------------------------------------

def select_indices(total, num):
    if num is None or num >= total:
        return list(range(total))
    idx = np.linspace(0, total - 1, num).round().astype(int)
    return sorted(set(idx.tolist()))


def natural_key(path):
    return [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", path.name.lower())]


def _resize(img, max_size):
    if max_size and max(img.size) > max_size:
        scale = max_size / max(img.size)
        new_size = (round(img.width * scale), round(img.height * scale))
        img = img.resize(new_size, Image.Resampling.LANCZOS)
    return img


def iter_video(path, num):
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        raise RuntimeError(f"unknown frame count: {path}")
    selected = set(select_indices(total, num))
    last = max(selected)
    frame_idx = 0
    while frame_idx <= last:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx in selected:
            yield f"frame {frame_idx}", Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        frame_idx += 1
    cap.release()


def iter_photos(folder, num):
    files = sorted((p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS), key=natural_key)
    if not files:
        raise RuntimeError(f"no images in folder: {folder}")
    for i in select_indices(len(files), num):
        with Image.open(files[i]) as img:
            yield files[i].name, ImageOps.exif_transpose(img).convert("RGB")


def step_frames(args, src, out):
    input_dir = out / "input"
    if input_dir.exists():
        shutil.rmtree(input_dir)
    input_dir.mkdir(parents=True)

    if src.is_file():
        frames = iter_video(src, args.num or 120)
    else:
        frames = iter_photos(src, args.num)

    mapping = []
    first_size = None
    for i, (source, img) in enumerate(frames):
        img = _resize(img, args.max_size)
        if first_size is None:
            first_size = img.size
        elif img.size != first_size:
            raise RuntimeError(f"image size differs: {source} {img.size} (first {first_size})")
        name = f"{i:04d}.png"
        img.save(input_dir / name)
        mapping.append(f"{name}\t{source}")
        if i % 10 == 0:
            log(f"frames: {i + 1} ({source})")
    if len(mapping) < 3:
        raise RuntimeError("need at least 3 images")
    (out / "mapping.txt").write_text("\n".join(mapping), encoding="utf-8")
    log(f"frames: {len(mapping)} images, {first_size[0]}x{first_size[1]}")


# -----------------------------------------------------------------------------
# COLMAP
# -----------------------------------------------------------------------------

def _find_colmap(explicit):
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    plugin_root = Path(__file__).resolve().parents[2]
    bundled = plugin_root / "ThirdParty" / "COLMAP"
    candidates += [bundled / "COLMAP.bat", bundled / "bin" / "colmap.exe"]
    candidates += [p for p in bundled.glob("*/COLMAP.bat")]
    candidates += [p for p in bundled.glob("*/bin/colmap.exe")]
    for c in candidates:
        if c.is_file():
            return str(c)
    found = shutil.which("colmap")
    if found:
        return found
    raise RuntimeError(
        "COLMAP not found. Run Setup/setup_exmesh_env.bat or set COLMAP_EXE."
    )


def _run(cmd, what):
    log(f"{what}: " + " ".join(str(c) for c in cmd[:2]) + " ...")
    start = time.time()
    proc = subprocess.run([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        tail = "\n".join(proc.stdout.splitlines()[-40:])
        raise RuntimeError(f"{what} failed (exit {proc.returncode}):\n{tail}")
    log(f"{what}: done in {time.time() - start:.0f}s")
    return proc.stdout


def _count_registered(model_dir):
    images_bin = model_dir / "images.bin"
    if not images_bin.is_file():
        return 0
    with images_bin.open("rb") as f:
        return int(np.frombuffer(f.read(8), dtype=np.uint64)[0])


def _object_feature_masks(args, input_dir, mask_dir):
    """COLMAP feature masks (<image name>.png, white = use): the object mask dilated by 2% of the image."""
    import cv2

    mask_dir.mkdir(parents=True)
    session = _create_rembg_session(args.mask_model)
    files = sorted(input_dir.glob("*.png"))
    for i, path in enumerate(files):
        with Image.open(path) as img:
            rgb = np.array(img.convert("RGB"))
        mask = make_mask(rgb, session, 0)
        r = max(1, int(0.02 * max(mask.shape)))
        mask = cv2.dilate(mask, np.ones((2 * r + 1, 2 * r + 1), np.uint8))
        Image.fromarray(mask.astype(np.uint8), "L").save(mask_dir / f"{path.name}.png")
        if i % 20 == 0 or i == len(files) - 1:
            log(f"colmap: object mask {i + 1}/{len(files)}")
    return mask_dir


def _colmap_sfm(args, colmap, input_dir, work, mask_dir):
    """Features, matching and mapping into work/ -> (largest model folder, registered images) or (None, 0)."""
    (work / "sparse").mkdir(parents=True)
    db = work / "database.db"
    gpu = "0" if args.no_gpu else "1"
    extract = [colmap, "feature_extractor",
               "--database_path", db,
               "--image_path", input_dir,
               "--ImageReader.single_camera", "1",
               "--ImageReader.camera_model", args.camera,
               "--SiftExtraction.peak_threshold", str(args.sift_peak),
               "--FeatureExtraction.use_gpu", gpu]
    if mask_dir is not None:
        extract += ["--ImageReader.mask_path", mask_dir]
    _run(extract, "colmap feature_extractor")

    num_frames = len(list(input_dir.glob("*.png")))
    matcher = args.matcher
    if matcher == "auto":
        matcher = "exhaustive" if num_frames <= 200 else "sequential"
    match_cmd = [colmap, f"{matcher}_matcher", "--database_path", db,
                 "--FeatureMatching.use_gpu", gpu]
    if matcher == "sequential":
        match_cmd += ["--SequentialMatching.overlap", "20"]
    _run(match_cmd, f"colmap {matcher}_matcher")

    _run([colmap, "mapper",
          "--database_path", db,
          "--image_path", input_dir,
          "--output_path", work / "sparse",
          "--Mapper.init_min_num_inliers", "50",
          "--Mapper.abs_pose_min_num_inliers", "15",
          "--Mapper.ba_global_function_tolerance", "0.000001"], "colmap mapper")
    models = [d for d in (work / "sparse").iterdir() if d.is_dir()]
    if not models:
        return None, 0
    best = max(models, key=_count_registered)
    return best, _count_registered(best)


def step_colmap(args, src, out):
    colmap = _find_colmap(args.colmap)
    log(f"colmap: using {colmap}")
    input_dir = out / "input"
    if not any(input_dir.glob("*.png")):
        raise RuntimeError(f"no frames in {input_dir} (run the frames step first)")

    work = out / "distorted"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    total = len(list(input_dir.glob("*.png")))

    best = registered = None
    if not args.background_features:
        # Match only features on the object (and a margin around it). When the object is moved or turned
        # between passes of a capture, background features register each pass in a different place
        # relative to the object; the passes then disagree on where the object is and training
        # averages them into a blob.
        mask_dir = _object_feature_masks(args, input_dir, work / "object_masks")
        best, registered = _colmap_sfm(args, colmap, input_dir, work / "object", mask_dir)
        log(f"colmap: object features registered {registered}/{total} images")
        if registered < total * 0.7:
            log("colmap: too few images with object features only, matching the whole images")
            best = None
    if best is None:
        best, registered = _colmap_sfm(args, colmap, input_dir, work / "full", None)
    if best is None:
        raise RuntimeError("COLMAP could not reconstruct any camera. "
                           "Use more overlapping photos / slower camera motion.")
    log(f"colmap: model {best.name} registered {registered}/{total} images")
    if registered < max(3, int(total * 0.3)):
        raise RuntimeError(
            f"COLMAP registered only {registered}/{total} images. Use more frames "
            "(slower camera motion / more overlap) or a more textured background.")
    if registered < total * 0.7:
        log("colmap: WARNING only part of the images were registered")

    for name in ("images", "sparse", "rejected"):  # rejected/: photos the init step left out of the old model
        if (out / name).exists():
            shutil.rmtree(out / name)
    _run([colmap, "image_undistorter",
          "--image_path", input_dir,
          "--input_path", best,
          "--output_path", out,
          "--output_type", "COLMAP"], "colmap image_undistorter")

    # image_undistorter writes sparse/*.bin -> move into sparse/0
    sparse = out / "sparse"
    (sparse / "0").mkdir(exist_ok=True)
    for f in sparse.iterdir():
        if f.is_file():
            shutil.move(str(f), str(sparse / "0" / f.name))
    for extra in ("stereo", "run-colmap-geometric.sh", "run-colmap-photometric.sh"):
        p = out / extra
        if p.is_dir():
            shutil.rmtree(p)
        elif p.is_file():
            p.unlink()
    log(f"colmap: undistorted dataset written to {out}")


# -----------------------------------------------------------------------------
# masks  (rembg logic from video2multiview, full-frame output)
# -----------------------------------------------------------------------------

def _create_rembg_session(model):
    try:
        import torch  # noqa: F401  loads the CUDA/cuDNN DLLs onnxruntime-gpu needs
    except Exception:
        pass
    from rembg import new_session

    providers = ["CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"]
    try:
        import onnxruntime

        available = set(onnxruntime.get_available_providers())
        providers = [p for p in providers if p in available] or ["CPUExecutionProvider"]
    except Exception:
        pass
    log(f"mask: rembg model {model}, providers {providers}")
    try:
        return new_session(model, providers=providers)
    except TypeError:
        return new_session(model)


def make_mask(rgb, session, erode_px):
    import cv2
    from rembg import remove

    soft = remove(Image.fromarray(rgb), session=session, only_mask=True, post_process_mask=True)
    mask = (np.array(soft) > 127).astype(np.uint8)
    if erode_px > 0:
        k = 2 * erode_px + 1
        mask = cv2.erode(mask, np.ones((k, k), np.uint8))
    return mask * 255


def step_mask(args, src, out):
    images_dir = out / "images"
    files = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not files:
        raise RuntimeError(f"no undistorted images in {images_dir} (run the colmap step first)")
    mask_dir = out / "mask"
    mask_dir.mkdir(exist_ok=True)
    session = _create_rembg_session(args.mask_model)

    empty = 0
    for i, path in enumerate(files):
        with Image.open(path) as img:
            rgb = np.array(img.convert("RGB"))
        mask = make_mask(rgb, session, args.erode)
        if not mask.any():
            empty += 1
        Image.fromarray(mask.astype(np.uint8), "L").save(mask_dir / f"{path.stem}.png")
        # Keep the exact file name COLMAP knows; alpha = mask (ExMesh reads it).
        Image.fromarray(np.dstack([rgb, mask]).astype(np.uint8), "RGBA").save(path, format="PNG")
        if i % 10 == 0 or i == len(files) - 1:
            log(f"mask: {i + 1}/{len(files)}")
    if empty:
        log(f"mask: WARNING {empty} image(s) produced an empty mask")


# -----------------------------------------------------------------------------
# visual hull -> mesh.ply
# -----------------------------------------------------------------------------

def _load_cameras(out):
    from depth_anything_3.utils.read_write_model import read_model

    cameras, images, points3d = read_model(str(out / "sparse" / "0"))
    views = []
    for image_id, data in sorted(images.items(), key=lambda x: x[1].name):
        cam = cameras[data.camera_id]
        if cam.model == "PINHOLE":
            fx, fy, cx, cy = cam.params[:4]
        elif cam.model == "SIMPLE_PINHOLE":
            fx = fy = cam.params[0]
            cx, cy = cam.params[1:3]
        else:
            raise RuntimeError(f"unexpected camera model: {cam.model}")
        views.append({
            "id": image_id, "name": data.name,
            "R": data.qvec2rotmat(), "t": np.asarray(data.tvec, dtype=np.float64),
            "K": (fx, fy, cx, cy), "w": cam.width, "h": cam.height,
        })
    return views, points3d


def _project(view, pts):
    cam = pts @ view["R"].T + view["t"]
    z = cam[:, 2]
    fx, fy, cx, cy = view["K"]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = fx * cam[:, 0] / z + cx
        v = fy * cam[:, 1] / z + cy
    inside = (z > 1e-6) & (u >= 0) & (v >= 0) & (u < view["w"] - 0.5) & (v < view["h"] - 0.5)
    return u, v, inside


def _load_masks(out, views, dilate_px=4):
    import cv2

    masks = []
    kernel = np.ones((2 * dilate_px + 1, 2 * dilate_px + 1), np.uint8)
    for view in views:
        with Image.open(out / "mask" / f"{Path(view['name']).stem}.png") as img:
            m = np.array(img.convert("L")) > 127
        masks.append(cv2.dilate(m.astype(np.uint8), kernel) > 0)
    return masks


def _object_bounds(views, masks, points3d):
    """Bounding cube of sparse points that land inside the masks."""
    by_id = {v["id"]: (v, m) for v, m in zip(views, masks)}
    obj = []
    for p in points3d.values():
        hits = total = 0
        for image_id in set(p.image_ids.tolist()):
            if image_id not in by_id:
                continue
            view, mask = by_id[image_id]
            u, v, inside = _project(view, p.xyz[None, :])
            total += 1
            if inside[0] and mask[int(v[0]), int(u[0])]:
                hits += 1
        if total >= 3 and hits >= 0.8 * total:
            obj.append(p.xyz)
    if len(obj) >= 30:
        obj = np.asarray(obj)
        lo, hi = np.percentile(obj, 1, axis=0), np.percentile(obj, 99, axis=0)
        center = (lo + hi) / 2
        half = (hi - lo).max() / 2 * 1.6
        log(f"hull: {len(obj)} sparse points on the object")
        return center, half
    # Fallback: point closest to all optical axes, size from camera distance.
    log("hull: few object points, using camera convergence point")
    A = np.zeros((3, 3))
    b = np.zeros(3)
    centers = []
    for view in views:
        c = -view["R"].T @ view["t"]
        d = view["R"].T @ np.array([0.0, 0.0, 1.0])
        P = np.eye(3) - np.outer(d, d)
        A += P
        b += P @ c
        centers.append(c)
    center = np.linalg.solve(A, b)
    half = 0.35 * np.median(np.linalg.norm(np.asarray(centers) - center, axis=1))
    return center, half


def _mask_in_frame(mask, margin=0.01):
    ys, xs = np.nonzero(mask)
    if len(xs) < 0.02 * mask.size:
        return False
    h, w = mask.shape
    m = margin * max(h, w)
    return xs.min() > m and ys.min() > m and xs.max() < w - 1 - m and ys.max() < h - 1 - m


def _rough_center_radius(views, masks):
    """Point nearest to every view's ray through its mask centroid, and a bounding radius from the
    silhouette half-angles of the views that show the whole object. Only a starting box for the hull."""
    import math

    A, b, rays = np.zeros((3, 3)), np.zeros(3), []
    for view, mask in zip(views, masks):
        fx, fy, cx, cy = view["K"]
        ys, xs = np.nonzero(mask)
        step = max(1, len(xs) // 20000)
        pix = np.stack([(xs[::step] + 0.5 - cx) / fx, (ys[::step] + 0.5 - cy) / fy, np.ones(len(xs[::step]))])
        r = view["R"].T @ pix
        r /= np.linalg.norm(r, axis=0)
        d = view["R"].T @ np.array([(xs.mean() + 0.5 - cx) / fx, (ys.mean() + 0.5 - cy) / fy, 1.0])
        d /= np.linalg.norm(d)
        P = np.eye(3) - np.outer(d, d)
        A += P
        b += P @ view["C"]
        rays.append(r)
    center = np.linalg.solve(A, b)
    radii = []
    for view, mask, r in zip(views, masks, rays):
        if _mask_in_frame(mask):
            axis = center - view["C"]
            dist = np.linalg.norm(axis)
            radii.append(dist * math.sin(math.acos(np.clip(((axis / dist) @ r).min(), -1, 1))))
    if not radii:
        raise RuntimeError("no photo shows the whole object inside the frame")
    return center, float(np.percentile(radii, 90))


def _carve(views, masks, use, center, half, res):
    axis = np.linspace(-half, half, res)
    grid = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), -1).reshape(-1, 3) + center
    inside = np.zeros(len(grid), np.int32)
    seen = np.zeros(len(grid), np.int32)
    for view, mask in ((v, m) for v, m, ok in zip(views, masks, use) if ok):
        u, v, ok = _project(view, grid)
        seen += ok
        inside[ok] += mask[v[ok].astype(np.int32), u[ok].astype(np.int32)]
    n = int(use.sum())
    keep = (seen >= 0.3 * n) & (inside >= seen - max(1, int(0.05 * n)))
    return grid[keep]


def _hull_agreement(views, masks, hull):
    """Share of the hull voxels that project inside each view's mask."""
    agreement = np.zeros(len(views))
    for i, (view, mask) in enumerate(zip(views, masks)):
        u, v, ok = _project(view, hull)
        if ok.any():
            agreement[i] = mask[v[ok].astype(np.int32), u[ok].astype(np.int32)].mean()
    return agreement


def _grow_consistent(views, masks, seed, center, radius, res=80, window=12, threshold=0.75):
    """Visual hull that starts from the photos taken around the seed and grows to every photo whose mask
    agrees with it. Returns (consistent views, agreement, hull voxel centers, voxel size)."""
    half = 1.5 * radius
    use = np.zeros(len(views), bool)
    use[max(0, seed - window):seed + window + 1] = True
    grown = 0
    for _ in range(10):
        hull = _carve(views, masks, use, center, half, res)
        if len(hull) < 50:
            return None
        # few photos from similar directions leave a long cone that always reaches the box
        if use.sum() >= 20 and grown < 2 and np.abs(hull - center).max() >= half * (1 - 2 / res):
            half *= 1.5
            grown += 1
            continue
        agreement = _hull_agreement(views, masks, hull)
        new_use = agreement >= threshold
        new_use[seed] = True
        center = (hull.min(0) + hull.max(0)) / 2
        if (new_use == use).all():
            break
        use = new_use
    return use, agreement, hull, 2 * half / (res - 1)


def _consistent_views(views, masks):
    """Find the largest group of photos whose masks agree on one object.

    COLMAP sometimes joins parts of a capture with a wrong relative pose (extreme close-ups can break the
    chain of matches). Each part is self-consistent, but the object is in a different place in each, and
    training on all of them averages the parts into a blob. The visual hull of the masks shows it: a view
    from the wrong part sees only a small share of the hull inside its mask. Returns (keep, agreement,
    center, half size of a box around the object)."""
    for view in views:
        view["C"] = -view["R"].T @ view["t"]
    center, radius = _rough_center_radius(views, masks)
    best = None
    for seed in range(0, len(views), max(1, len(views) // 8)):
        found = _grow_consistent(views, masks, seed, center, radius)
        if found is not None and (best is None or found[0].sum() > best[0].sum()):
            best = found
        if best is not None and best[0].sum() == len(views):
            break
    if best is None:
        raise RuntimeError("the masks do not agree on any volume (check the masks and the COLMAP poses)")
    keep, agreement, hull, voxel = best
    lo, hi = hull.min(0) - voxel, hull.max(0) + voxel
    return keep, agreement, (lo + hi) / 2, (hi - lo).max() / 2 * 1.25


def _drop_views(out, views, masks, keep):
    """Remove the rejected photos from sparse/0 (the full model is kept in sparse/0_all) and move their
    image, mask and depth files to rejected/, so every later step uses the consistent photos only."""
    from depth_anything_3.utils.read_write_model import read_model, write_model

    sparse = out / "sparse" / "0"
    backup = out / "sparse" / "0_all"
    if not backup.exists():
        shutil.copytree(sparse, backup)
    cameras, images, points3d = read_model(str(sparse))
    kept_ids = {v["id"] for v, k in zip(views, keep) if k}
    images = {i: im for i, im in images.items() if i in kept_ids}
    tracks = {}
    for pid, p in points3d.items():
        sel = np.isin(p.image_ids, list(kept_ids))
        if sel.sum() >= 2:
            tracks[pid] = p._replace(image_ids=p.image_ids[sel], point2D_idxs=p.point2D_idxs[sel])
    write_model(cameras, images, tracks, str(sparse), ext=".bin")
    rejected = out / "rejected"
    for view, k in zip(views, keep):
        if k:
            continue
        stem = Path(view["name"]).stem
        for folder, pattern in (("images", view["name"]), ("mask", f"{stem}.png"),
                                ("mono_priors/da3", f"{stem}.npz")):
            src = out / folder / pattern
            if src.is_file():
                (rejected / folder).mkdir(parents=True, exist_ok=True)
                shutil.move(str(src), str(rejected / folder / pattern))
    views[:] = [v for v, k in zip(views, keep) if k]
    masks[:] = [m for m, k in zip(masks, keep) if k]


def _restore_rejected(out):
    """Undo _drop_views so the check starts again from every registered photo."""
    backup = out / "sparse" / "0_all"
    if backup.exists():
        shutil.rmtree(out / "sparse" / "0")
        shutil.copytree(backup, out / "sparse" / "0")
    rejected = out / "rejected"
    if rejected.exists():
        for f in [f for f in rejected.rglob("*") if f.is_file()]:
            dst = out / f.relative_to(rejected)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(f), str(dst))
        shutil.rmtree(rejected)


def _hull_mesh(args, views, masks, center, half):
    import open3d as o3d
    from scipy import ndimage
    from skimage import measure

    res = int(args.hull_res)
    axis = np.linspace(-half, half, res)
    grid = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), -1).reshape(-1, 3) + center
    seen = np.zeros(len(grid), np.int32)
    outside = np.zeros(len(grid), np.int32)
    for view, mask in zip(views, masks):
        u, v, inside = _project(view, grid)
        idx = np.nonzero(inside)[0]
        seen[idx] += 1
        hit = mask[v[idx].astype(np.int32), u[idx].astype(np.int32)]
        outside[idx[~hit]] += 1
    n = len(views)
    # Carve a voxel when it falls outside the silhouette in more than ~3% of the
    # views that see it (tolerates a few bad masks); require enough coverage.
    tolerance = np.maximum(1, (0.03 * seen).astype(np.int32))
    occupied = (seen >= max(3, int(0.3 * n))) & (outside <= tolerance)
    vol = occupied.reshape(res, res, res)
    if vol.sum() < 50:
        raise RuntimeError("visual hull is empty (masks and cameras do not agree)")
    labels, count = ndimage.label(vol)
    if count > 1:
        sizes = ndimage.sum(vol, labels, range(1, count + 1))
        vol = labels == (int(np.argmax(sizes)) + 1)
    if (vol[0].any() or vol[-1].any() or vol[:, 0].any() or vol[:, -1].any()
            or vol[:, :, 0].any() or vol[:, :, -1].any()):
        log("hull: WARNING hull touches the bounding box (object may be cut off)")

    smooth = ndimage.gaussian_filter(vol.astype(np.float32), 1.0)
    padded = np.pad(smooth, 1)
    step = axis[1] - axis[0]
    verts, faces, _, _ = measure.marching_cubes(padded, 0.5, spacing=(step, step, step))
    verts = verts - step + (center - half)

    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(verts.astype(np.float64)),
        o3d.utility.Vector3iVector(faces.astype(np.int32)),
    )
    mesh.vertex_colors = o3d.utility.Vector3dVector(np.full((len(mesh.vertices), 3), 0.5))
    return mesh


# -----------------------------------------------------------------------------
# PGSR -> mesh.ply
# -----------------------------------------------------------------------------

def _exmesh_python(args):
    if args.exmesh_python.strip().strip('"'):
        return Path(args.exmesh_python.strip().strip('"'))
    # rb_prep and exmesh are sibling envs: <conda>/envs/<name>/python.exe
    return Path(sys.executable).resolve().parent.parent / "exmesh" / "python.exe"


def _run_logged(command, cwd, tag):
    """Run a child process, keep its output in the log, report tqdm progress as [RB] lines."""
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    process = subprocess.Popen(
        [str(c) for c in command], cwd=str(cwd), env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    tail = deque(maxlen=30)
    last_report = 0.0
    last_percent = None
    pending = b""
    while True:
        chunk = process.stdout.read1(65536)
        if not chunk:
            break
        parts = re.split(rb"[\r\n]", pending + chunk)
        pending = parts.pop()
        for part in parts:
            line = part.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            progress = re.search(r"(\d+)%\|", line)
            if progress is None:
                print(line, flush=True)
                tail.append(line)
            elif progress.group(1) != last_percent and (
                    time.time() - last_report > 15 or progress.group(1) == "100"):
                last_report = time.time()
                last_percent = progress.group(1)
                log(f"{tag}: {last_percent}%")
    code = process.wait()
    if code != 0:
        errors = [t for t in tail if "Error" in t or "error" in t]
        raise RuntimeError(f"{tag} exited with code {code}: {(errors or list(tail) or ['no output'])[-1]}")


def _link_or_copy(src, dst):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _pgsr_mesh(args, out, views, center, half):
    import open3d as o3d
    from depth_anything_3.utils.read_write_model import read_model, write_model

    python = _exmesh_python(args)
    if not python.is_file():
        raise RuntimeError(f"exmesh env not found: {python}")
    if not (PGSR_DIR / "train.py").is_file():
        raise RuntimeError(f"PGSR not found: {PGSR_DIR}")

    # PGSR uses fixed distances (TSDF voxel and depth range, neighbour-view
    # baseline) tuned for DTU, where the object sits in the unit sphere. Train it
    # on a copy of the scene in that frame: centered on the object, scaled so the
    # padded object bounds are [-1, 1]^3. The mesh is mapped back afterwards.
    scale = 1.0 / half
    work = out / "pgsr"
    if work.exists():
        shutil.rmtree(work)
    (work / "sparse" / "0").mkdir(parents=True)
    (work / "images").mkdir()
    cameras, images, points3d = read_model(str(out / "sparse" / "0"))
    images = {k: im._replace(tvec=scale * (im.qvec2rotmat() @ center + im.tvec))
              for k, im in images.items()}
    points3d = {k: p._replace(xyz=scale * (p.xyz - center)) for k, p in points3d.items()}
    write_model(cameras, images, points3d, str(work / "sparse" / "0"), ext=".bin")
    for im in images.values():  # RGBA: PGSR uses the alpha as mask in the TSDF fusion
        _link_or_copy(out / "images" / im.name, work / "images" / im.name)

    dists = np.array([np.linalg.norm(-v["R"].T @ v["t"] - center) for v in views]) * scale
    median = float(np.median(dists))
    model = work / "model"
    log(f"init: PGSR {args.pgsr_iters} iterations on {len(images)} views "
        f"(camera distance {median:.2f} object half sizes)")
    _run_logged([
        python, "-u", "train.py", "-s", work, "-m", model, "--quiet",
        "-r", args.pgsr_res, "--ncc_scale", "0.5", "--iterations", args.pgsr_iters,
        # DTU: 1.5 at ~3.5 units from the object
        "--multi_view_max_dis", f"{0.43 * median:.4f}",
        "--multi_view_min_dis", f"{0.003 * median:.5f}",
    ], PGSR_DIR, "init: PGSR train")
    log("init: PGSR TSDF fusion")
    _run_logged([
        python, "-u", "render.py", "-m", model, "--quiet", "--skip_test",
        "--num_cluster", "1", "--use_depth_filter",
        "--voxel_size", args.pgsr_voxel,
        "--max_depth", f"{dists.max() + 2.0:.3f}",  # far corner of the [-1, 1]^3 box
    ], PGSR_DIR, "init: PGSR render")

    mesh = o3d.io.read_triangle_mesh(str(model / "mesh" / "tsdf_fusion_post.ply"))
    if len(mesh.triangles) < 1000:
        raise RuntimeError(f"PGSR mesh has only {len(mesh.triangles)} faces")
    vertices = np.asarray(mesh.vertices) / scale + center
    mesh.vertices = o3d.utility.Vector3dVector(vertices)
    if not args.keep_pgsr:
        shutil.rmtree(work, ignore_errors=True)
    return mesh


def _save_init_mesh(mesh, out, max_faces, tag):
    import open3d as o3d

    mesh.remove_duplicated_vertices()
    mesh.remove_degenerate_triangles()
    mesh.remove_unreferenced_vertices()
    if len(mesh.triangles) > max_faces:
        mesh = mesh.simplify_quadric_decimation(max_faces)
    # Decimation can split off small pieces; drop those under 1% of the faces.
    clusters, counts, _ = mesh.cluster_connected_triangles()
    counts = np.asarray(counts)
    mesh.remove_triangles_by_mask(counts[np.asarray(clusters)] < 0.01 * counts.sum())
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    # Normals must point outward: flip the winding if most of them point inward.
    vertices = np.asarray(mesh.vertices)
    normals = np.asarray(mesh.vertex_normals)
    outward = np.mean(np.sum((vertices - vertices.mean(0)) * normals, axis=1) > 0)
    if outward < 0.5:
        mesh.triangles = o3d.utility.Vector3iVector(np.asarray(mesh.triangles)[:, ::-1].copy())
        mesh.compute_vertex_normals()
    o3d.io.write_triangle_mesh(str(out / "mesh.ply"), mesh)
    extent = np.ptp(np.asarray(mesh.vertices), axis=0)
    log(f"{tag}: mesh.ply {len(mesh.vertices)} vertices, {len(mesh.triangles)} faces, "
        f"size {extent[0]:.3f} x {extent[1]:.3f} x {extent[2]:.3f}")


def step_init(args, src, out):
    _restore_rejected(out)
    views, points3d = _load_cameras(out)
    masks = _load_masks(out, views)
    try:
        keep, agreement, center, half = _consistent_views(views, masks)
    except RuntimeError as exc:
        log(f"init: WARNING view consistency check failed, using every photo: {exc}")
        center, half = _object_bounds(views, masks, points3d)
    else:
        if not keep.all():
            names = [Path(v["name"]).stem for v, k in zip(views, keep) if not k]
            log(f"init: {len(names)} of {len(views)} photos disagree with the others "
                f"(wrong COLMAP pose or bad mask), left out: {' '.join(names)}")
            if keep.sum() < max(10, 0.3 * len(views)):
                raise RuntimeError(f"only {int(keep.sum())} of {len(views)} photos agree on one object; "
                                   "the capture is probably split into parts COLMAP could not join")
            _drop_views(out, views, masks, keep)
        log(f"init: {len(views)} consistent photos, object box half size {half:.3f}")
    if args.init == "pgsr":
        try:
            mesh = _pgsr_mesh(args, out, views, center, half)
            _save_init_mesh(mesh, out, args.pgsr_faces, "init (PGSR)")
            args.init_used = "pgsr"
            return
        except Exception as exc:
            log(f"init: WARNING PGSR failed, using the visual hull instead: {exc}")
    mesh = _hull_mesh(args, views, masks, center, half)
    _save_init_mesh(mesh, out, args.hull_faces, "init (hull)")
    args.init_used = "hull"


# -----------------------------------------------------------------------------
# Depth Anything 3
# -----------------------------------------------------------------------------

def step_da3(args, src, out):
    import torch
    from depth_anything_3.api import DepthAnything3
    from depth_anything_3.utils.read_write_model import read_model

    sparse_dir = out / "sparse" / "0"
    cameras, colmap_images, _ = read_model(str(sparse_dir))
    entries = []
    for _, data in sorted(colmap_images.items(), key=lambda x: x[1].name):
        image_path = out / "images" / data.name
        if not image_path.is_file():
            continue
        extrinsic = np.eye(4)
        extrinsic[:3, :3] = data.qvec2rotmat()
        extrinsic[:3, 3] = data.tvec
        cam = cameras[data.camera_id]
        if cam.model == "PINHOLE":
            fx, fy, cx, cy = cam.params[:4]
        elif cam.model == "SIMPLE_PINHOLE":
            f, cx, cy = cam.params[:3]
            fx = fy = f
        else:
            raise RuntimeError(f"unexpected camera model after undistortion: {cam.model}")
        intrinsic = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
        entries.append((image_path, extrinsic, intrinsic))
    if not entries:
        raise RuntimeError(f"no images listed in {sparse_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"da3: loading {args.da3_model} on {device} (first run downloads weights)")
    model = DepthAnything3.from_pretrained(args.da3_model).to(device)
    model.eval()

    out_dir = out / "mono_priors" / "da3"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    chunk = max(1, args.da3_chunk)
    for start in range(0, len(entries), chunk):
        batch = entries[start:start + chunk]
        rgbs = []
        for p, _, _ in batch:
            with Image.open(p) as img:
                rgbs.append(np.array(img.convert("RGB")))
        ext = np.stack([e for _, e, _ in batch]).astype(np.float32)
        ixt = np.stack([k for _, _, k in batch]).astype(np.float32)
        with torch.inference_mode():
            pred = model.inference(rgbs, extrinsics=ext, intrinsics=ixt, process_res=args.da3_res)
        for j, (p, _, _) in enumerate(batch):
            save = {"depth": np.round(pred.depth[j], 6)}
            if getattr(pred, "conf", None) is not None:
                save["conf"] = np.round(pred.conf[j], 2)
            np.savez_compressed(out_dir / f"{p.stem}.npz", **save)
        log(f"da3: {min(start + chunk, len(entries))}/{len(entries)}")
        if device.type == "cuda":
            torch.cuda.empty_cache()


# -----------------------------------------------------------------------------

STEP_FUNCS = {"frames": step_frames, "colmap": step_colmap, "mask": step_mask,
              "init": step_init, "da3": step_da3}


def _dataset_complete(out):
    images = [p for p in (out / "images").glob("*") if p.suffix.lower() in IMAGE_EXTS]
    if not images or not (out / "sparse" / "0" / "images.bin").is_file() or not (out / "mesh.ply").is_file():
        return False
    stems = {p.stem for p in images}
    masks = {p.stem for p in (out / "mask").glob("*.png")}
    depths = {p.stem for p in (out / "mono_priors" / "da3").glob("*.npz")}
    return stems <= masks and stems <= depths


def main():
    args = parse_args()
    src = Path(args.input.strip().strip('"'))
    out = Path(args.out.strip().strip('"'))
    steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    unknown = [s for s in steps if s not in STEP_FUNCS]
    if unknown:
        raise SystemExit(f"unknown step(s): {unknown}")
    if "frames" in steps and not src.exists():
        raise SystemExit(f"input not found: {src}")

    out.mkdir(parents=True, exist_ok=True)
    marker = out / MARKER_NAME
    if marker.exists():
        marker.unlink()

    total_start = time.time()
    for i, step in enumerate(s for s in ALL_STEPS if s in steps):
        log(f"STEP {step} ({i + 1}/{len(steps)})")
        STEP_FUNCS[step](args, src, out)

    if all(s in steps for s in ALL_STEPS) or _dataset_complete(out):
        marker.write_text(json.dumps({
            "version": MARKER_VERSION,
            "source": str(src.resolve()),
            "source_mtime": src.stat().st_mtime if src.exists() else None,
            "num": args.num,
            "max_size": args.max_size,
            "mask_model": args.mask_model,
            "init": getattr(args, "init_used", None),
            "da3_model": args.da3_model,
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        }, indent=2), encoding="utf-8")
    log(f"DONE in {time.time() - total_start:.0f}s -> {out}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # report a single readable line to Unreal
        log(f"ERROR {exc}")
        raise

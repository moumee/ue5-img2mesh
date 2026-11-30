"""ExMesh Stage-II (material/environment) helpers. Runs OUTSIDE Unreal.

Run with the Stage-II Python (numpy + Pillow), never imported by the editor.

  prepare      ExMesh dataset + simplified LOD (OBJ/UV/texture) ->
               Stage-II input folder (INTEGRATION.md of ThirdParty/ExMeshStage2):
                 xatlas_version.obj, xatlas_version_texture.png,
                 sparse/0/cameras.txt (PINHOLE), sparse/0/images.txt,
                 images/<NAME> (RGBA, alpha = mask)
  environment  environment_linear.npy (Stage-II world lat-long) ->
               Radiance .hdr in Unreal's long-lat cubemap convention

The Stage-II backend itself (rendering, loss, optimization, preset) is used
unchanged; this file only prepares its input and converts its output.
"""

import argparse
import json
import math
import os
import shutil
import struct
import sys
from pathlib import Path

MIN_VIEWS = 49          # frozen 45 train + 4 held-out split
NEAR, FAR = 0.1, 10.0   # Stage-II clip range (backend constants)
DEPTH_LO, DEPTH_HI = 0.15, 9.0


def log(message):
    print(f"[stage2] {message}", flush=True)


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


# ---------------------------------------------------------------------------
# COLMAP model (text or binary), cameras + image poses only
# ---------------------------------------------------------------------------

_MODEL_PARAMS = {0: ("SIMPLE_PINHOLE", 3), 1: ("PINHOLE", 4), 2: ("SIMPLE_RADIAL", 4),
                 3: ("RADIAL", 5), 4: ("OPENCV", 8), 5: ("OPENCV_FISHEYE", 8),
                 6: ("FULL_OPENCV", 12), 7: ("FOV", 5), 8: ("SIMPLE_RADIAL_FISHEYE", 4),
                 9: ("RADIAL_FISHEYE", 5), 10: ("THIN_PRISM_FISHEYE", 12)}


def _pinhole(model, params):
    if model == "PINHOLE":
        return [float(p) for p in params[:4]]
    if model == "SIMPLE_PINHOLE":
        f, cx, cy = (float(p) for p in params[:3])
        return [f, f, cx, cy]
    raise ValueError(f"Stage-II needs undistorted PINHOLE cameras, got {model}")


def read_colmap(sparse):
    """{camera_id: (w, h, [fx, fy, cx, cy])}, [(image_id, q, t, camera_id, name)]."""
    sparse = Path(sparse)
    cameras, images = {}, []
    if (sparse / "cameras.txt").is_file() and (sparse / "images.txt").is_file():
        for line in (sparse / "cameras.txt").read_text(encoding="utf-8").splitlines():
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            row = line.split()
            cameras[int(row[0])] = (int(row[2]), int(row[3]), _pinhole(row[1], row[4:]))
        lines = [l for l in (sparse / "images.txt").read_text(encoding="utf-8").splitlines()]
        index = 0
        while index < len(lines):
            line = lines[index]
            index += 1
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            row = line.split(maxsplit=9)
            images.append((int(row[0]), [float(x) for x in row[1:5]],
                           [float(x) for x in row[5:8]], int(row[8]), row[9].strip()))
            index += 1  # POINTS2D line (not needed by Stage-II)
        return cameras, images
    if not ((sparse / "cameras.bin").is_file() and (sparse / "images.bin").is_file()):
        raise FileNotFoundError(f"No COLMAP model (txt or bin) in {sparse}")
    with open(sparse / "cameras.bin", "rb") as stream:
        for _ in range(struct.unpack("<Q", stream.read(8))[0]):
            cid, model_id, width, height = struct.unpack("<iiQQ", stream.read(24))
            name, count = _MODEL_PARAMS.get(model_id, (f"MODEL_{model_id}", 0))
            if not count:
                raise ValueError(f"Unknown COLMAP camera model id {model_id}")
            params = struct.unpack("<" + "d" * count, stream.read(8 * count))
            cameras[cid] = (width, height, _pinhole(name, params))
    with open(sparse / "images.bin", "rb") as stream:
        for _ in range(struct.unpack("<Q", stream.read(8))[0]):
            values = struct.unpack("<idddddddi", stream.read(64))
            name = bytearray()
            while True:
                char = stream.read(1)
                if char in (b"\x00", b""):
                    break
                name += char
            points = struct.unpack("<Q", stream.read(8))[0]
            stream.seek(24 * points, os.SEEK_CUR)
            images.append((values[0], list(values[1:5]), list(values[5:8]), values[8],
                           name.decode("utf-8")))
    return cameras, images


def quaternion_matrix(q):
    w, x, y, z = q
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]]


# ---------------------------------------------------------------------------
# prepare
# ---------------------------------------------------------------------------

def _find_mask(dataset, image_name):
    stem = Path(image_name).stem
    for folder in ("mask", "masks"):
        root = dataset / folder
        if not root.is_dir():
            continue
        for candidate in (root / image_name, root / (stem + ".png"),
                          root / (stem + ".jpg")):
            if candidate.is_file():
                return candidate
        if stem.isdigit():  # DTU: images/0000.png <-> mask/000.png
            for candidate in root.iterdir():
                if candidate.stem.isdigit() and int(candidate.stem) == int(stem):
                    return candidate
    return None


def _link_or_copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def _write_rgba_image(dataset, name, size, target):
    """images/<NAME> as RGBA of camera size. Returns the name written in images.txt."""
    from PIL import Image

    source = dataset / "images" / name
    if not source.is_file():
        raise FileNotFoundError(f"Image listed in COLMAP model is missing: {source}")
    with Image.open(source) as image:
        if image.size != tuple(size):
            raise ValueError(f"{name}: image {image.size} does not match camera {tuple(size)} "
                             "(Stage-II needs the undistorted full-size images)")
        if image.mode == "RGBA" and source.suffix.lower() == ".png":
            if image.getchannel("A").getextrema()[0] < 255:
                _link_or_copy(source, target / name)
                return name
        mask_path = _find_mask(dataset, name)
        if mask_path is None:
            if image.mode == "RGBA":
                rgba = image.copy()
            else:
                raise ValueError(f"{name}: no alpha channel and no mask/ file (Stage-II needs "
                                 "the object mask as alpha)")
        else:
            with Image.open(mask_path) as mask:
                if mask.size != image.size:
                    mask = mask.resize(image.size, Image.NEAREST)
                alpha = mask.convert("L").point(lambda v: 255 if v > 127 else 0)
            rgba = image.convert("RGB")
            rgba.putalpha(alpha)
    out_name = str(Path(name).with_suffix(".png").as_posix())
    (target / out_name).parent.mkdir(parents=True, exist_ok=True)
    rgba.save(target / out_name, format="PNG")
    return out_name


def _read_obj_vertices(path):
    vertices = []
    with open(path, encoding="utf-8", errors="replace") as stream:
        for line in stream:
            if line.startswith("v "):
                parts = line.split()
                vertices.append((float(parts[1]), float(parts[2]), float(parts[3])))
    if not vertices:
        raise ValueError(f"No vertices in {path}")
    return vertices


def _depth_range(vertices, poses):
    """Min/max camera-space depth of the mesh over all views (positive side)."""
    import numpy as np

    points = np.asarray(vertices, dtype=np.float64)
    lo, hi, behind = math.inf, 0.0, 0
    for _iid, q, t, _cid, _name in poses:
        depth = points @ np.asarray(quaternion_matrix(q))[2] + t[2]
        front = depth[depth > 0]
        behind += int((depth <= 0).sum())
        if len(front):
            lo, hi = min(lo, float(front.min())), max(hi, float(front.max()))
    return lo, hi, behind


def _write_scaled_obj(source, target, scale):
    """Copy the OBJ, multiplying v by scale. vt/f (UV atlas, indices) unchanged."""
    with open(source, encoding="utf-8", errors="replace") as stream, \
            open(target, "w", encoding="utf-8", newline="\n") as out:
        for line in stream:
            if line.startswith(("mtllib", "usemtl")):
                continue
            if scale != 1.0 and line.startswith("v "):
                parts = line.split()
                line = "v " + " ".join(repr(float(x) * scale) for x in parts[1:4]) + "\n"
            out.write(line)


def prepare(args):
    dataset = Path(args.dataset).resolve()
    output = Path(args.output).resolve()
    report = Path(args.report).resolve()
    cameras, images = read_colmap(dataset / "sparse" / "0")
    names = {name for *_rest, name in images}
    if len(names) < MIN_VIEWS:
        reason = (f"Stage-II needs at least {MIN_VIEWS} views (frozen 45/4 split); "
                  f"the dataset has {len(names)}")
        if args.skip_if_unsupported:
            log(f"skipped: {reason}")
            write_json(report, dict(status="skipped", reason=reason))
            return 0
        raise ValueError(reason)

    vertices = _read_obj_vertices(args.mesh)
    lo, hi, behind = _depth_range(vertices, images)
    if not math.isfinite(lo) or hi <= 0:
        raise ValueError("The mesh is not in front of any camera: mesh and COLMAP model "
                         "are not in the same world frame")
    if behind:
        log(f"warning: {behind} vertex/view pairs lie behind a camera")
    # A uniform similarity (mesh v and camera t scaled together) keeps every
    # projection identical and only moves depths into the backend's near/far range.
    scale = 1.0
    if lo < DEPTH_LO or hi > DEPTH_HI:
        if hi / lo > DEPTH_HI / DEPTH_LO:
            raise ValueError(f"Depth range {lo:.4g}..{hi:.4g} cannot fit Stage-II "
                             f"near/far {NEAR}..{FAR}")
        scale = math.sqrt(DEPTH_LO * DEPTH_HI / (lo * hi))
        log(f"depth {lo:.4g}..{hi:.4g} -> scaling mesh and cameras by {scale:.6g}")

    if output.exists():
        raise FileExistsError(f"Stage-II input folder already exists: {output}")
    sparse = output / "sparse" / "0"
    sparse.mkdir(parents=True)
    _write_scaled_obj(args.mesh, output / "xatlas_version.obj", scale)
    from PIL import Image
    with Image.open(args.texture) as texture:
        texture.convert("RGB").save(output / "xatlas_version_texture.png", format="PNG")

    lines = ["# Camera list with one line of data per camera:",
             "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]"]
    for cid, (width, height, params) in sorted(cameras.items()):
        lines.append(f"{cid} PINHOLE {width} {height} " + " ".join(repr(p) for p in params))
    (sparse / "cameras.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    lines = ["# Image list with two lines of data per image:",
             "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME",
             "#   POINTS2D[] as (X, Y, POINT3D_ID)"]
    for count, (iid, q, t, cid, name) in enumerate(sorted(images, key=lambda r: r[4]), 1):
        if cid not in cameras:
            raise ValueError(f"{name}: unknown camera id {cid}")
        width, height, _params = cameras[cid]
        written = _write_rgba_image(dataset, name, (width, height), output / "images")
        pose = " ".join(repr(float(x)) for x in [*q, *(v * scale for v in t)])
        lines += [f"{iid} {pose} {cid} {written}", ""]  # blank POINTS2D line is required
        if count % 10 == 0:
            log(f"images {count}/{len(images)}")
    (sparse / "images.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    write_json(report, dict(status="ready", input=str(output), views=len(names),
                            scale=scale, depth_range=[lo, hi],
                            mesh=str(Path(args.mesh).resolve()),
                            texture=str(Path(args.texture).resolve()),
                            dataset=str(dataset)))
    log(f"input ready: {output} ({len(names)} views, scale {scale:.6g})")
    return 0


# ---------------------------------------------------------------------------
# environment
# ---------------------------------------------------------------------------

def _write_hdr(path, rgb):
    """Radiance RGBE with standard per-scanline RLE (literal runs only)."""
    import numpy as np

    height, width, _ = rgb.shape
    rgb = np.maximum(np.nan_to_num(rgb.astype(np.float64), nan=0.0, posinf=0.0), 0.0)
    peak = rgb.max(axis=2)
    mantissa, exponent = np.frexp(peak)
    scale = np.where(peak > 1e-32, mantissa * 256.0 / np.maximum(peak, 1e-32), 0.0)
    rgbe = np.zeros((height, width, 4), dtype=np.uint8)
    rgbe[..., :3] = np.clip(rgb * scale[..., None], 0, 255).astype(np.uint8)
    rgbe[..., 3] = np.where(peak > 1e-32, exponent + 128, 0).astype(np.uint8)
    with open(path, "wb") as out:
        out.write(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n")
        out.write(f"-Y {height} +X {width}\n".encode("ascii"))
        for row in rgbe:
            out.write(bytes([2, 2, width >> 8, width & 255]))
            for channel in range(4):
                data = row[:, channel].tobytes()
                for start in range(0, width, 128):
                    chunk = data[start:start + 128]
                    out.write(bytes([len(chunk)]) + chunk)


def environment(args):
    """Resample Stage-II lat-long into Unreal's long-lat cubemap convention.

    Stage-II (INTEGRATION.md): theta = pi*v, phi = 2*pi*u,
        d = (sin t sin p, cos t, sin t cos p)          (row 0 = +Y pole)
    Unreal long-lat import (TextureCompressor LookupLongLat), Unreal world d':
        u' = (1 + atan2(d'.x, -d'.y) / pi) / 2,   v' = acos(d'.z) / pi
    --rotation maps a Stage-II world direction to an Unreal world direction
    (row-major 3x3, d' = M d).
    """
    import numpy as np

    source = np.load(args.npy).astype(np.float64)
    if source.ndim != 3 or source.shape[2] != 3:
        raise ValueError(f"Unexpected environment shape {source.shape}")
    rotation = np.asarray([float(x) for x in args.rotation], dtype=np.float64).reshape(3, 3)
    src_h, src_w, _ = source.shape
    height = int(args.height or src_h)
    width = 2 * height

    v = (np.arange(height) + 0.5) / height
    u = (np.arange(width) + 0.5) / width
    uu, vv = np.meshgrid(u, v)
    lat = vv * np.pi                    # from +Z
    lon = (2.0 * uu - 1.0) * np.pi      # atan2(x, -y)
    d_ue = np.stack([np.sin(lat) * np.sin(lon), -np.sin(lat) * np.cos(lon), np.cos(lat)], -1)
    d = d_ue @ rotation                 # M^T d' (M orthonormal)
    theta = np.arccos(np.clip(d[..., 1], -1.0, 1.0))
    phi = np.mod(np.arctan2(d[..., 0], d[..., 2]), 2.0 * np.pi)

    # Bilinear sample at texel centres, wrap in u, clamp in v.
    x = phi / (2.0 * np.pi) * src_w - 0.5
    y = np.clip(theta / np.pi * src_h - 0.5, 0, src_h - 1)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = (x - x0)[..., None], (y - y0)[..., None]
    x0 %= src_w
    x1, y1 = (x0 + 1) % src_w, np.minimum(y0 + 1, src_h - 1)
    result = ((source[y0, x0] * (1 - fx) + source[y0, x1] * fx) * (1 - fy)
              + (source[y1, x0] * (1 - fx) + source[y1, x1] * fx) * fy)
    _write_hdr(args.output, result.astype(np.float32))
    log(f"environment written: {args.output} ({width}x{height})")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("prepare")
    p.add_argument("--dataset", required=True, help="ExMesh dataset (images/, sparse/0, mask/)")
    p.add_argument("--mesh", required=True, help="Simplified OBJ with UV atlas")
    p.add_argument("--texture", required=True, help="Initial sRGB texture of that OBJ")
    p.add_argument("--output", required=True, help="New Stage-II input folder")
    p.add_argument("--report", required=True, help="JSON report (ready / skipped)")
    p.add_argument("--skip-if-unsupported", action="store_true",
                   help="Write a 'skipped' report instead of failing when views < 49")
    e = commands.add_parser("environment")
    e.add_argument("--npy", required=True)
    e.add_argument("--output", required=True)
    e.add_argument("--rotation", required=True, nargs=9)
    e.add_argument("--height", type=int, default=0)
    args = parser.parse_args(argv)
    return prepare(args) if args.command == "prepare" else environment(args)


if __name__ == "__main__":
    sys.exit(main())

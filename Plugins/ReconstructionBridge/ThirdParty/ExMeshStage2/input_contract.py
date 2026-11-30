"""Validate the existing loader's supported subset before CUDA preparation."""

import math
from pathlib import Path


def validate_input(root):
    from PIL import Image

    root = Path(root).resolve()
    for name in ("xatlas_version.obj", "xatlas_version_texture.png",
                 "sparse/0/cameras.txt", "sparse/0/images.txt"):
        if not (root / name).is_file():
            raise ValueError(f"Missing input file: {name}")
    vertices, uvs, faces = [], [], []
    for line in (root / "xatlas_version.obj").read_text(encoding="utf-8").splitlines():
        parts = line.split("#", 1)[0].split()
        if not parts:
            continue
        if parts[0] in {"v", "vt"}:
            count = 3 if parts[0] == "v" else 2
            values = list(map(float, parts[1:]))
            if len(values) != count or not all(map(math.isfinite, values)):
                raise ValueError("Use finite OBJ v x y z and vt u v records")
            (vertices if parts[0] == "v" else uvs).append(values)
        elif parts[0] == "f":
            if len(parts) != 4:
                raise ValueError("OBJ must be triangulated")
            face = []
            for corner in parts[1:]:
                fields = corner.split("/")
                if len(fields) < 2 or not fields[1]:
                    raise ValueError("Every OBJ corner requires a UV index")
                face.append((int(fields[0]), int(fields[1])))
            faces.append(face)
    if not vertices or not uvs or not faces:
        raise ValueError("OBJ requires vertices, UV atlas and triangles")
    if any(not (1 <= v <= len(vertices) and 1 <= u <= len(uvs))
           for face in faces for v, u in face):
        raise ValueError("OBJ supports positive 1-based geometry and UV indices only")
    if any(not 0 <= value <= 1 for uv in uvs for value in uv):
        raise ValueError("Use a UV atlas within [0,1]")
    with Image.open(root / "xatlas_version_texture.png") as image:
        image.load()
    cameras = {}
    for line in (root / "sparse/0/cameras.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        row = line.split()
        if len(row) != 8 or row[1] != "PINHOLE":
            raise ValueError("Only undistorted COLMAP PINHOLE cameras are supported")
        cid, width, height = int(row[0]), int(row[2]), int(row[3])
        intrinsics = list(map(float, row[4:]))
        if cid in cameras or min(width, height, *intrinsics[:2]) <= 0 or not all(map(math.isfinite, intrinsics)):
            raise ValueError("Invalid or duplicate PINHOLE camera")
        cameras[cid] = (width, height)
    names, ids = set(), set()
    lines = iter((root / "sparse/0/images.txt").read_text(encoding="utf-8").splitlines())
    for line in lines:
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        row = line.split(maxsplit=9)
        if len(row) != 10:
            raise ValueError("Invalid COLMAP image pose record")
        iid, cid, name = int(row[0]), int(row[8]), row[9].strip()
        pose = list(map(float, row[1:8]))
        if not all(map(math.isfinite, pose)) or sum(x*x for x in pose[:4]) == 0:
            raise ValueError("Invalid quaternion or translation")
        if cid not in cameras or name in names or iid in ids:
            raise ValueError("Unknown camera or duplicate image record")
        observations = next(lines, None)
        if observations is None or len(observations.split()) % 3:
            raise ValueError("Each COLMAP pose requires a POINTS2D line (may be blank)")
        fields = observations.split()
        for k in range(0, len(fields), 3):
            if not all(math.isfinite(float(x)) for x in fields[k:k+2]):
                raise ValueError("Nonfinite POINTS2D coordinate")
            int(fields[k+2])
        path = (root / "images" / name).resolve()
        if not path.is_relative_to((root / "images").resolve()):
            raise ValueError("Image names must stay inside images/")
        with Image.open(path) as image:
            if image.size != cameras[cid] or image.mode != "RGBA":
                raise ValueError(f"Image must match camera size and contain an alpha mask: {name}")
            if image.getchannel("A").getextrema()[1] <= 127:
                raise ValueError(f"No foreground alpha > 0.5: {name}")
            image.load()
        names.add(name)
        ids.add(iid)
    if len(names) < 49:
        raise ValueError("At least 49 distinct views are required for the frozen 45/4 split")
    return dict(vertices=len(vertices), triangles=len(faces), uv_vertices=len(uvs),
                available_views=len(names), cameras=len(cameras))

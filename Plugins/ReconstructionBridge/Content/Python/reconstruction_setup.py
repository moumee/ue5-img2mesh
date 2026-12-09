"""One-click environment setup for ReconstructionBridge.

Checks what the plugin needs outside Unreal (ExMesh submodule, the "exmesh" and
"rb_prep" conda envs, COLMAP, ComfyUI for Pixal3D quick generation) and runs
Setup/setup_exmesh_env.bat in a console window to install whatever is missing.
The only manual prerequisite is Miniconda.

Entry points:
    Tools > Reconstruction Bridge Setup...    -> run_setup()
    editor startup (once per session)         -> prompt_if_missing()
"""

import json
import os
import shutil
import subprocess
from pathlib import Path

import unreal

PLUGIN_ROOT = Path(__file__).resolve().parents[2]
SETUP_BAT = PLUGIN_ROOT / "Setup" / "setup_exmesh_env.bat"
EXMESH_ROOT = PLUGIN_ROOT / "ThirdParty" / "ExMesh"
PIXAL3D_ITEM = 'Pixal3D quick generation (ComfyUI, "comfyui" conda env)'
NUMBA_ITEM = 'Numba in the "exmesh" conda env (faster LOD simplification)'
RTX50_ITEM = 'PyTorch for RTX 50 GPUs (CUDA 12.8) in the "exmesh" and "rb_prep" conda envs'
MINICONDA_URL = "https://docs.conda.io/en/latest/miniconda.html"
TITLE = "Reconstruction Bridge Setup"

if "_startup_tick" not in globals():
    _startup_tick = None


def _skip_prompt_flag():
    saved = Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_saved_dir()))
    return saved / "ReconstructionBridge" / "skip_setup_prompt"


def find_conda():
    """Path of conda.bat, or None (same search order as setup_exmesh_env.bat)."""
    home = Path.home()
    local = Path(os.environ.get("LOCALAPPDATA", home / "AppData" / "Local"))
    for base in (
        home / "miniconda3",
        home / "anaconda3",
        home / "miniforge3",
        local / "miniconda3",
        Path("C:/ProgramData/miniconda3"),
        Path("C:/ProgramData/anaconda3"),
    ):
        candidate = base / "condabin" / "conda.bat"
        if candidate.is_file():
            return candidate
    found = shutil.which("conda.bat")
    return Path(found) if found else None


def missing_components():
    """Human readable list of what is not installed yet (empty = ready)."""
    import reconstruction_prepare

    exmesh_python = reconstruction_prepare.exmesh_python()
    missing = []
    if not (EXMESH_ROOT / "train.py").is_file():
        missing.append("ExMesh source (git submodule)")
    if not exmesh_python.is_file():
        missing.append('ExMesh training env ("exmesh" conda env)')
    elif not _has_package(exmesh_python, "numba"):
        missing.append(NUMBA_ITEM)
    if not reconstruction_prepare.prep_python().is_file():
        missing.append('Preprocessing env ("rb_prep" conda env)')
    if _needs_cuda_12_8() and any(
            python.is_file() and _torch_cuda(python) < (12, 8)
            for python in (exmesh_python, reconstruction_prepare.prep_python())):
        missing.append(RTX50_ITEM)
    if reconstruction_prepare.colmap_executable() is None:
        missing.append("COLMAP")
    if not pixal3d_ready():
        missing.append(PIXAL3D_ITEM)
    return missing


def _has_package(python, package):
    """True when the conda env of this python.exe has the package (no subprocess)."""
    return (Path(python).parent / "Lib" / "site-packages" / package / "__init__.py").is_file()


def _gpu_compute_capability():
    """Major compute capability of the first NVIDIA GPU (nvidia-smi), or None."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
        return int(out.split()[0].split(".")[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def _needs_cuda_12_8():
    """RTX 50 (Blackwell, compute capability 12) has no kernels in torch builds before CUDA 12.8."""
    major = _gpu_compute_capability()
    return major is not None and major >= 10


def _torch_cuda(python):
    """CUDA version of the torch in the conda env of this python.exe, e.g. (12, 1); (0, 0) if unknown."""
    version = Path(python).parent / "Lib" / "site-packages" / "torch" / "version.py"
    try:
        for line in version.read_text(encoding="utf-8").splitlines():
            if line.startswith("cuda"):
                value = line.split("=", 1)[1].strip().strip("'\"")
                return tuple(int(x) for x in value.split(".")[:2])
    except (OSError, ValueError, IndexError):
        pass
    return (0, 0)


def pixal3d_ready():
    """True when the quick mode can use Pixal3D, or when Pixal3D is not wanted
    (Saved/ExMeshLOD/settings.json "quick_generator": "triposr")."""
    import reconstruction_lod_v2

    try:
        settings = json.loads(reconstruction_lod_v2._SETTINGS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        settings = {}
    if str(settings.get("quick_generator", "")).lower() == "triposr":
        return True
    return reconstruction_lod_v2.pixal3d_installed(settings)


def setup_target(missing):
    """Only Pixal3D or only Numba missing: install just that; otherwise run the full setup."""
    if missing == [PIXAL3D_ITEM]:
        return "pixal3d"
    if missing == [NUMBA_ITEM]:
        return "exmesh"
    if missing and set(missing) <= {RTX50_ITEM, NUMBA_ITEM}:
        return "envs"
    return "all"


def _ask_install_miniconda():
    answer = unreal.EditorDialog.show_message(
        TITLE,
        "Miniconda is required but was not found.\n\n"
        "Install Miniconda (default options, 'Just Me'), then run\n"
        "Tools > Reconstruction Bridge Setup... again.\n\n"
        "Open the Miniconda download page now?",
        unreal.AppMsgType.YES_NO,
    )
    if answer == unreal.AppReturnType.YES:
        unreal.SystemLibrary.launch_url(MINICONDA_URL)


def launch_setup(target="all"):
    """Run setup_exmesh_env.bat in a new console window (non-blocking)."""
    subprocess.Popen(
        ["cmd.exe", "/k", "call", str(SETUP_BAT), target],
        cwd=str(SETUP_BAT.parent),
        creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0),
    )
    unreal.log(f"ReconstructionBridge: started {SETUP_BAT.name} {target}")


def run_setup():
    """Menu entry: install or repair everything the plugin needs."""
    if find_conda() is None:
        _ask_install_miniconda()
        return
    missing = missing_components()
    target = setup_target(missing)
    if missing:
        status = "Missing:\n  - " + "\n  - ".join(missing)
    else:
        status = "Everything is already installed. Running setup again repairs/updates it."
    if target == "pixal3d":
        size = ("Setup opens a console window and downloads about 13 GB "
                "(PyTorch, ComfyUI, Pixal3D models). It takes 10-30 minutes.\n")
    elif target == "exmesh":
        size = ("Setup opens a console window and installs the missing Python packages "
                'into the "exmesh" conda env. It takes a few minutes.\n')
    elif target == "envs":
        size = ('Setup opens a console window and replaces PyTorch in the "exmesh" and "rb_prep" '
                "conda envs with the CUDA 12.8 build RTX 50 GPUs need (about 7 GB). "
                "It takes 10-20 minutes.\n")
    else:
        size = ("Setup opens a console window and downloads about 20-25 GB "
                "(PyTorch x3, COLMAP, Pixal3D models). It takes 20-60 minutes.\n")
    answer = unreal.EditorDialog.show_message(
        TITLE,
        status
        + "\n\n" + size
        + "Requires an NVIDIA GPU (RTX 20 series or newer) and driver 580 or newer (CUDA 13).\n\n"
        "When the console says \"Setup finished.\", restart the editor.\n\n"
        "Start setup now?",
        unreal.AppMsgType.YES_NO,
    )
    if answer == unreal.AppReturnType.YES:
        launch_setup(target)


def prompt_if_missing():
    """Ask once per editor session if something is missing (deferred to the first tick)."""
    global _startup_tick
    if _startup_tick is not None:
        return

    def _on_tick(_delta):
        global _startup_tick
        unreal.unregister_slate_post_tick_callback(_startup_tick)
        _startup_tick = None
        try:
            _prompt_now()
        except Exception as exc:
            unreal.log_warning(f"ReconstructionBridge: setup check failed: {exc}")

    _startup_tick = unreal.register_slate_post_tick_callback(_on_tick)


def _prompt_now():
    missing = missing_components()
    if not missing:
        return
    unreal.log_warning(
        "ReconstructionBridge: not installed yet ("
        + ", ".join(missing)
        + "). Run Tools > Reconstruction Bridge Setup..."
    )
    flag = _skip_prompt_flag()
    if flag.is_file() and RTX50_ITEM not in missing:  # the old torch does not run at all on RTX 50
        return
    answer = unreal.EditorDialog.show_message(
        TITLE,
        "Reconstruction Bridge setup is not complete on this PC.\n\nMissing:\n  - "
        + "\n  - ".join(missing)
        + "\n\nSet it up now?\n\n"
        "Yes: start setup   No: don't ask again   Cancel: ask next time\n"
        "(You can always run Tools > Reconstruction Bridge Setup...)",
        unreal.AppMsgType.YES_NO_CANCEL,
    )
    if answer == unreal.AppReturnType.YES:
        run_setup()
    elif answer == unreal.AppReturnType.NO:
        flag.parent.mkdir(parents=True, exist_ok=True)
        flag.write_text("delete this file to get the setup prompt again\n", encoding="utf-8")

# Source from Bash after activating the environment created by setup.sh.
_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
export PI05_MODEL_ROOT=${PI05_MODEL_ROOT:-"$_root/work"}
PI05_MODEL_ROOT=$(realpath -m -- "$PI05_MODEL_ROOT") || { unset _root; return 1; }
export OPENPI_SRC="$_root/third_party/openpi"
export OPENPI_DATA_HOME="$PI05_MODEL_ROOT/cache/openpi"
export LIBERO_CONFIG_PATH="$PI05_MODEL_ROOT/libero_config"
export PYTHONPATH="$_root:$OPENPI_SRC/src:$OPENPI_SRC/packages/openpi-client/src:$_root/third_party/libero:$_root/third_party/LiftQuant"
export JAX_PLATFORMS=cpu TOKENIZERS_PARALLELISM=false
export MUJOCO_GL=${MUJOCO_GL:-egl} PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-egl}
export PI05_FUSED_24TO8=${PI05_FUSED_24TO8:-1}

# Avoid LIBERO's interactive first-import prompt on headless machines.
python - "$_root/third_party/libero/libero/libero" <<'PY' || { unset _root; return 1; }
import json
import os
from pathlib import Path
import sys

base = Path(sys.argv[1])
paths = {"benchmark_root": base, "bddl_files": base / "bddl_files", "init_states": base / "init_files",
         "datasets": Path(os.environ["PI05_MODEL_ROOT"]) / "libero", "assets": base / "assets"}
paths["datasets"].mkdir(parents=True, exist_ok=True)
config = Path(os.environ["LIBERO_CONFIG_PATH"]) / "config.yaml"
if not config.exists():
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(json.dumps(paths, default=str, indent=2))
PY
unset _root

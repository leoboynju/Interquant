#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

if [[ -L .venv || -L third_party ]]; then
    echo 'Use repository-local .venv and third_party directories.' >&2
    exit 1
fi

checkout() {
    local dir=$1 url=$2 revision=$3 head
    if [[ ! -e $dir && ! -L $dir ]]; then
        git init --quiet "$dir"
        git -C "$dir" remote add origin "$url"
    fi
    if [[ -L $dir || ! -d $dir/.git || -L $dir/.git ]] ||
        [[ $(git -C "$dir" remote get-url origin) != "$url" ]]; then
        echo "Expected an independent checkout of $url at $dir." >&2
        return 1
    fi
    if ! head=$(git -C "$dir" rev-parse --verify HEAD 2>/dev/null); then
        git -C "$dir" fetch --depth=1 origin "$revision"
        git -C "$dir" checkout --quiet --detach FETCH_HEAD
        head=$(git -C "$dir" rev-parse HEAD)
    fi
    if [[ $head != "$revision" ]]; then
        echo "$dir is at $head; expected $revision." >&2
        return 1
    fi
}

mkdir -p third_party
checkout third_party/openpi https://github.com/Physical-Intelligence/openpi.git 215abfb217dbac7d5f1273282331b9b1866c0479
checkout third_party/libero https://github.com/Lifelong-Robot-Learning/LIBERO.git f78abd68ee283de9f9be3c8f7e2a9ad60246e95c
checkout third_party/LiftQuant https://github.com/Heliulu/LiftQuant.git 72b3875c770e4579639931fed89dc95e4067edac

if [[ ! -e .venv ]]; then
    python3.11 -m venv .venv
fi
py=.venv/bin/python
"$py" -I - <<'PY'
from pathlib import Path
import subprocess
import sys

if sys.version_info[:2] != (3, 11) or Path(sys.prefix).resolve() != Path('.venv').resolve():
    raise SystemExit('Expected Python 3.11 in the repository-local .venv.')

liftquant = Path('third_party/LiftQuant')
source = Path('quantize/tmplinear.py')
path = liftquant / source
if path.is_symlink() or path.parent.is_symlink():
    raise SystemExit(f'Expected a regular file in the LiftQuant checkout: {path}')
original = subprocess.check_output(['git', '-C', str(liftquant), 'show', f'HEAD:{source}'])
before = b'        if self.root == 8:\n'
if original.count(before) != 2:
    raise SystemExit('Unexpected LiftQuant constructor layout.')
patched = original.replace(before, b'        if self.root in (4, 8):\n')
current = path.read_bytes()
if current == original:
    path.write_bytes(patched)
elif current != patched:
    raise SystemExit(f'Unexpected local changes in {path}; leaving it untouched.')
PY

"$py" -Im pip --isolated install --index-url https://download.pytorch.org/whl/cu128 \
    torch==2.8.0+cu128 torchvision==0.23.0+cu128
"$py" -Im pip --isolated install -r requirements.txt

transformers_dir=$("$py" -Ic 'import sysconfig; print(sysconfig.get_path("purelib") + "/transformers")')
cp -R third_party/openpi/src/openpi/models_pytorch/transformers_replace/. "$transformers_dir/"
"$py" -I - <<'PY'
from transformers.models.siglip.check import check_whether_transformers_replace_is_installed_correctly

if not check_whether_transformers_replace_is_installed_correctly():
    raise SystemExit('The OpenPI Transformers overlay is missing.')
PY

#!/usr/bin/env bash
set -euo pipefail

fail() { printf 'MicrosMambaSR install: %s\n' "$*" >&2; exit 1; }

[[ "$(uname -s)" == Linux ]] || fail 'This installer targets Linux with an NVIDIA GPU.'
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
repo_dir=$(pwd -P)
for file in setup.py requirements.txt README.md VERSION basicsr/__init__.py; do
    [[ -f "$file" ]] || fail "Missing $file. Put install.sh and requirements.txt in the complete release checkout."
done

env_name=${MICROSMAMBA_ENV:-microsmambasr}
[[ "$env_name" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ && "$env_name" != base ]] \
    || fail 'MICROSMAMBA_ENV must be a Conda environment name other than base.'

torch_spec='torch==2.13.0+cu126'
vision_spec='torchvision==0.28.0+cu126'
mamba_spec='mamba-ssm==2.3.2.post1'
if grep -Eiq '^[[:space:]]*(basicsr|nvidia-[[:alnum:]_-]+|cuda-(toolkit|bindings|pathfinder))[[:space:]]*([<=>!~@;]|$)' requirements.txt; then
    fail 'requirements.txt still looks like the full environment export. Replace it with the release requirements.txt.'
fi
for spec in "$torch_spec" "$vision_spec" "$mamba_spec"; do
    grep -Fxq -- "$spec" requirements.txt || fail "Release requirements.txt must contain $spec."
done

conda_bin=${CONDA_EXE:-}
if [[ ! -x "$conda_bin" ]]; then
    conda_bin=$(command -v conda || true)
fi
[[ -n "$conda_bin" && -x "$conda_bin" ]] || fail 'Install Conda and make its executable available before running this script.'

conda_base=$("$conda_bin" info --base)
base_python="$conda_base/bin/python"
[[ -x "$base_python" ]] || fail 'Could not find Python in the Conda base environment.'
# Look up the environment without treating a failed activation as a missing env.
prefix=$("$conda_bin" env list --json | "$base_python" -c '
import json, pathlib, sys
prefixes = [p for p in json.load(sys.stdin)["envs"] if pathlib.Path(p).name == sys.argv[1]]
if len(prefixes) > 1:
    sys.exit("Multiple Conda environments have that name; choose a unique MICROSMAMBA_ENV.")
print(prefixes[0] if prefixes else "")
' "$env_name")

if [[ -n "$prefix" ]]; then
    [[ "$prefix" != "$conda_base" ]] || fail 'Choose a name that does not point to the Conda base environment.'
    printf 'Using Conda environment: %s\n' "$prefix"
    run=("$conda_bin" run --no-capture-output --prefix "$prefix")
else
    printf 'Creating Conda environment: %s\n' "$env_name"
    "$conda_bin" create --yes --name "$env_name" python=3.11 pip
    run=("$conda_bin" run --no-capture-output --name "$env_name")
fi
"${run[@]}" python -c 'import sys; sys.version_info[:2] == (3, 11) or sys.exit("Python 3.11 is required; choose a new MICROSMAMBA_ENV.")'
"${run[@]}" python -m pip --version

printf '\n[1/3] Installing PyTorch and torchvision (CUDA 12.6)\n'
"${run[@]}" python -m pip install --index-url https://download.pytorch.org/whl/cu126 \
    "$torch_spec" "$vision_spec"
"${run[@]}" python -c 'import sys, torch; torch.cuda.is_available() or sys.exit("PyTorch cannot see an NVIDIA GPU. Check the driver and GPU visibility.")'

printf '\n[2/3] Installing Mamba against the installed PyTorch\n'
# Also satisfy the attached BasicSR setup.py's legacy build requirements.
"${run[@]}" python -m pip install 'setuptools==78.1.0' wheel packaging ninja Cython 'numpy==2.0.2'
if [[ -n ${MICROSMAMBA_MAMBA_WHEEL:-} ]]; then
    [[ -f "$MICROSMAMBA_MAMBA_WHEEL" && "$MICROSMAMBA_MAMBA_WHEEL" == *.whl ]] \
        || fail 'MICROSMAMBA_MAMBA_WHEEL must point to a matching local .whl file.'
    # Replace only Mamba if a reviewer explicitly provides a compatible binary wheel.
    wheel_path=$(realpath -- "$MICROSMAMBA_MAMBA_WHEEL")
    "${run[@]}" python -m pip install --no-deps --force-reinstall "$wheel_path"
fi
mamba_env=(env "MAX_JOBS=${MAX_JOBS:-2}")

if [[ -z ${MICROSMAMBA_MAMBA_WHEEL:-} ]]; then
    if [[ -z ${CC:-} && -z ${CXX:-} ]] &&
       gcc12=$(command -v gcc-12) &&
       gxx12=$(command -v g++-12); then
        mamba_env+=("CC=$gcc12" "CXX=$gxx12")
    else
        if [[ -n ${CC:-} ]]; then mamba_env+=("CC=$CC"); fi
        if [[ -n ${CXX:-} ]]; then mamba_env+=("CXX=$CXX"); fi
    fi
fi

if ! "${run[@]}" "${mamba_env[@]}" python -m pip install \
    --no-build-isolation --constraint requirements.txt "$mamba_spec"; then
    fail 'Mamba installation failed. Check the compiler/toolkit in the build log or supply a matching Mamba wheel.'
fi

printf '\n[3/3] Installing and checking the local BasicSR fork\n'
"${run[@]}" env BASICSR_EXT=False python -m pip install --no-build-isolation -e .
"${run[@]}" python -m pip check
"${run[@]}" python -I - "$repo_dir" <<'PY'
from importlib.metadata import version
from pathlib import Path
import sys

import torch
import torchvision
import selective_scan_cuda
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
import basicsr

source = Path(basicsr.__file__).resolve()
if not source.is_relative_to(Path(sys.argv[1]) / "basicsr"):
    raise SystemExit(f"BasicSR did not import from this checkout: {source}")

with torch.no_grad():
    u = torch.ones(1, 8, 16, device="cuda")
    a = -torch.ones(8, 4, device=u.device)
    bc = torch.ones(1, 4, 16, device=u.device)
    y = selective_scan_fn(u, u, a, bc, bc)
    torch.cuda.synchronize()
    if y.shape != u.shape or not torch.isfinite(y).all().item():
        raise SystemExit("The Mamba CUDA smoke test returned invalid output.")

print(f"PyTorch {torch.__version__}, torchvision {torchvision.__version__}, CUDA {torch.version.cuda}")
print(f"Mamba {version('mamba-ssm')}: CUDA selective scan passed")
print(f"BasicSR: {source}")
PY

printf '\nInstallation complete. Activate it with: conda activate %q\n' "${prefix:-$env_name}"

#!/usr/bin/env bash
# Run the notebooks inside Google's published Colab runtime image, the way a participant's
# first two cells would: pip-install the lab package on top of what Colab preinstalls, then
# execute. Catches what the uv-based CI can't see: Colab's Python, its library versions, and
# whether our install disturbs them.
#
#   docker run --rm -v "$PWD:/repo" -w /repo --entrypoint bash \
#     us-docker.pkg.dev/colab-images/public/cpu-runtime:latest tools/colab_check.sh
#
# In CI this is the CPU image: GitHub's runners have no GPU. tools/gpu_check.sh runs this same
# script in the GPU image on a rented T4, for the CUDA paths (mixed precision, memory).
set -euo pipefail

versions() {
    python - <<'PY'
from importlib.metadata import PackageNotFoundError, version

for name in ("torch", "transformers", "accelerate", "huggingface-hub", "numpy", "pandas",
             "pyarrow", "scikit-learn", "ipywidgets", "matplotlib"):
    try:
        print(f"{name}=={version(name)}")
    except PackageNotFoundError:
        print(f"{name} (not installed)")
PY
}

python --version
before=$(versions)
echo "--- preinstalled on this Colab image"
echo "$before"

# The install cell, pointed at this checkout rather than at main.
pip install -q ./src/packages/fast

after=$(versions)
if [ "$before" != "$after" ]; then
    echo "--- installing the lab package changed Colab's preinstalled libraries:"
    diff <(echo "$before") <(echo "$after") || true
    # A swapped torch is the one that breaks a GPU lab mid-install (see pyproject.toml).
    if [ "$(echo "$before" | grep '^torch')" != "$(echo "$after" | grep '^torch')" ]; then
        echo "torch was replaced. The package must not pull its own torch on Colab."
        exit 1
    fi
fi

# Colab's kernels load a debugger that warns about frozen modules on every start.
export PYDEVD_DISABLE_FILE_VALIDATION=1
python -u tools/run_notebooks.py "$@"

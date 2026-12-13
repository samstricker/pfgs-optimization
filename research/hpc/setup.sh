#!/bin/bash
# One-time setup on the Imperial HPC. Run on the LOGIN node from the repo root:
#   bash research/hpc/setup.sh
# Safe to run again (e.g. after $EPHEMERAL deleted the model after 30 days).
set -eo pipefail

MODEL="${MODEL:-Qwen/Qwen3.5-27B}"

if [ ! -f pyproject.toml ]; then
    echo "Run this from the pfgs-optimization folder."; exit 1
fi

if ! curl -sI --max-time 10 https://huggingface.co >/dev/null; then
    echo "No internet on this node. Exit this job and run setup on the login node instead."
    exit 1
fi

echo "=== 1/4 Installing uv (if missing)"
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi
# Use uv's own self-contained Python. A Python from the login node's modules
# needs libraries that compute nodes do not load, so jobs could not start it.
export UV_PYTHON_PREFERENCE=only-managed
# Same Python as the laptop; newer versions have no torch wheels yet.
export UV_PYTHON=3.12

echo "=== 2/4 Installing the project environment (.venv)"
uv sync --group research

echo "=== 3/4 Installing vLLM in its own environment (~/venvs/vllm)"
if [ ! -x "$HOME/venvs/vllm/bin/vllm" ]; then
    uv venv "$HOME/venvs/vllm" --python 3.12
    uv pip install --python "$HOME/venvs/vllm/bin/python" vllm
fi

echo "=== 4/4 Downloading $MODEL to \$EPHEMERAL/hf (about 55 GB, can take a while)"
export HF_HOME="$EPHEMERAL/hf"
"$HOME/venvs/vllm/bin/hf" download "$MODEL"

echo "=== Checking the bio data files"
for f in research/.local/bio_is/is_6d.json \
         research/.local/bio_opt/bio_mean_std_r_cpurity.json \
         research/.local/dbiolab_defaults/MTP_1.json \
         research/.local/dbiolab_defaults/recipe.json; do
    [ -f "$f" ] || echo "MISSING: $f (copy research/.local from your laptop)"
done

echo "=== Checking both environments start without the login node's libraries"
env -u LD_LIBRARY_PATH .venv/bin/python -c "import paretodo, helpers, dbiolab" \
    && echo "project environment OK"
env -u LD_LIBRARY_PATH "$HOME/venvs/vllm/bin/python" -c "import vllm" \
    && echo "vLLM environment OK"

echo "=== Setup done"

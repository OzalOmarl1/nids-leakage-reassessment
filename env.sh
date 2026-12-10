# Source in every shell/script of this project: keeps ALL caches, downloads and temp files on F: (inside research/).
R="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export UV_CACHE_DIR="$R/.uv-cache" PIP_CACHE_DIR="$R/.cache/pip" HF_HOME="$R/.cache/hf" TORCH_HOME="$R/.cache/torch" \
       XDG_CACHE_HOME="$R/.cache/xdg" MPLCONFIGDIR="$R/.cache/mpl" WANDB_DIR="$R/.cache/wandb" WANDB_CACHE_DIR="$R/.cache/wandb" \
       WANDB_MODE=disabled TMP="$R/.tmp" TEMP="$R/.tmp" TMPDIR="$R/.tmp" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export GRAPHIDS_NUM_WORKERS=1

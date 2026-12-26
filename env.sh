#!/usr/bin/env bash

_vla_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$_vla_root/.cache/huggingface/hub}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$_vla_root/.cache/huggingface/datasets}"
export HF_XET_CACHE="${HF_XET_CACHE:-$_vla_root/.cache/huggingface/xet}"
export HF_LEROBOT_HOME="${HF_LEROBOT_HOME:-$_vla_root/.cache/lerobot}"
export TORCH_HOME="${TORCH_HOME:-$_vla_root/.cache/torch}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$_vla_root/.cache/pip}"
unset _vla_root

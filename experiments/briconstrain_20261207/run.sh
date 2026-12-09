#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source experiments/component_policy/env.sh
export PYTHONPATH="$PWD/experiments/briconstrain_20261207:$PWD/experiments/framed_experience:$PWD/experiments/native_world_model:$PWD/experiments/whole_layout:$PWD/experiments/connection_transfer:$PWD/scripts:$PWD:$PYTHONPATH"
if [[ -n "${E2_EXTRA_PYTHONPATH:-}" ]]; then
    export PYTHONPATH="$E2_EXTRA_PYTHONPATH:$PYTHONPATH"
fi
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
exec .venv_stage4/bin/python -Bu "$@"

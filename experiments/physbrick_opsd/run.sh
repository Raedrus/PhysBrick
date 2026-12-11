#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source experiments/component_policy/env.sh
export PYTHONPATH="$PWD/src:$PWD/experiments/briconstrain_20261207:$PWD/experiments/framed_experience:$PWD/experiments/native_world_model:$PWD/experiments/whole_layout:$PWD/experiments/connection_transfer:$PWD/experiments/assembly_experience:$PWD/experiments/physbrick_week1:$PWD/experiments/physbrick_week2:$PWD/experiments/physbrick_opsd:$PWD/scripts:$PWD:$PYTHONPATH"
export BRICKNET_DATA="$PWD/data/resources"
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
exec .venv_stage4/bin/python -Bu "$@"

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
exec bash experiments/physbrick_opsd/run.sh experiments/physbrick_opsd/diagnostic/vehicle_pilot.py "$@"

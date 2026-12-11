#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
pilot=experiments/physbrick_large_assembly_v1
dest=outputs/thesis_physics/physbrick_large_assembly_v1
mkdir -p "$dest"
{
    date -Iseconds
    printf 'cwd=%q\n' "$PWD"
    printf '%q ' bash "$pilot/run.sh" "$@"
    printf '\n'
} >> "$dest/commands.log"
export E2_EXTRA_PYTHONPATH="$PWD/$pilot:$PWD/experiments/physbrick_week1:$PWD/experiments/physbrick_week2:$PWD/experiments/physbrick_week3:$PWD/experiments/physbrick_consequence_v1"
exec /usr/bin/time -a -o "$dest/resources.log" -f "args=$* elapsed=%e user=%U sys=%S maxrss_kib=%M exit=%x" \
    bash experiments/briconstrain_20261207/run.sh "$pilot/large.py" "$@"

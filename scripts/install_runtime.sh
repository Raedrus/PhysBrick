#!/usr/bin/env bash
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
bundle="$repo/runtime_bundle"
name=physbrick-runtime-20261209
checksums="$name.parts.sha256"
cd -- "$bundle"

mapfile -t parts < <(awk '{print $2}' "$checksums")
if (( ${#parts[@]} == 0 )); then
    printf 'The runtime manifest contains no parts.\n' >&2
    exit 1
fi
for part in "${parts[@]}"; do
    if [[ ! -f "$part" ]] || head -c 80 "$part" | grep -aq '^version https://git-lfs.github.com/spec/v1'; then
        printf 'Fetch the runtime bundle with git lfs pull from the PhysBrick checkout.\n' >&2
        exit 1
    fi
done

sha256sum --check --quiet "$checksums"
cat -- "${parts[@]}" | tar --zstd --skip-old-files -xf - -C "$repo"
cd -- "$repo"
bash outputs/physbrick_runtime/run.sh --verify-assets

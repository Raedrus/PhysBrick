# PhysBrick runtime bundle

This is the offline caption-to-CAD setup stored in the private PhysBrick repo with Git LFS. It includes the pinned BrickNet model stack, the Mixed DPOP adapter from update 150, connector lookup tables, part-collision meshes, LDraw rendering assets, and the nominal physics registries. The optional checked recipe bank contains 1,140 one-placement recipes and 460 two-placement recipes from 183 training families.

## Install

Use Linux with Git LFS, zstd, Python 3.11, and a CUDA GPU with BF16 support. For an existing checkout, pull the latest code and run `git lfs pull` before the installer.

```bash
git lfs install
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/Raedrus/PhysBrick.git
cd PhysBrick
git lfs pull
bash scripts/install_runtime.sh
python3.11 -m venv .venv_stage4
.venv_stage4/bin/python -m pip install -r requirements-stage4.lock
```

The installer verifies the Git LFS archive parts, preserves existing files, and checks the extracted runtime. It installs untracked assets under `data/` and `outputs/`. Both are ignored by Git apart from the checker-profile file already tracked in the repo. The bundle uses the repo's existing model loader, catalogue controller, physics checker, and independent replay.

## Generate a build

```bash
bash outputs/physbrick_runtime/run.sh \
  --caption "A little square yellow table with a flat top and four short legs." \
  --out outputs/physbrick_runs/table.json --render
```

The default uses four proposal draws at the start and two on later steps. The JSON records the search and replay. A nonempty build also produces an LDraw model and, with `--render`, two PNG views.

To try saved procedures, run with a new output path:

```bash
bash outputs/physbrick_runtime/run.sh \
  --caption "A small LEGO desk lamp with a black stem and a red lampshade." \
  --recipes sequence --out outputs/physbrick_runs/lamp.json --render
```

`--recipes one_step` tries only single placements. `--recipes sequence` enables linked procedures as well. These two settings use the registered width-four search; each proposed recipe is checked on the receiving assembly. The trace shows any recipe attempts and commits.

`PHYSBRICK_PYTHON=/path/to/python` selects an existing compatible environment.

The BrickNet dataset is transferred separately. Generating captions, replaying placements, and trying saved recipes work without it.

## Optional visual scoring

The two PNG views can be inspected directly. The separate evaluation utilities use these public model revisions. Download them only if you need scoring, and use your own captions and reference CAD for evaluation.

```bash
.venv_stage4/bin/hf download google/siglip2-giant-opt-patch16-384 \
  --revision a713301b217d38485fb2204c808367d10bc3cc40 \
  --local-dir data/models/google--siglip2-giant-opt-patch16-384/a713301b217d38485fb2204c808367d10bc3cc40
.venv_stage4/bin/hf download Qwen/Qwen2-VL-7B-Instruct \
  --revision eed13092ef92e448dd6875b2a00151bd3f7db0ac \
  --local-dir data/models/Qwen--Qwen2-VL-7B-Instruct/eed13092ef92e448dd6875b2a00151bd3f7db0ac
.venv_stage4/bin/hf download facebook/dinov2-base \
  --revision f9e44c814b77203eaa57a6bdbbd535f21ede1415 \
  --local-dir data/models/facebook--dinov2-base/f9e44c814b77203eaa57a6bdbbd535f21ede1415
```

## Provenance

`manifest.json` records the repo revision, model revisions, and the registered adapter and bank checksums. `ASSET_SHA256SUMS` covers the bundled files. Upstream model cards, the Qwen license, and the LDraw license notices are included alongside their assets. The colliders are the BrickNet convex meshes used by the pinned checkout.

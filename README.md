# PhysBrick

PhysBrick builds a digital LEGO assembly from a text caption. BrickNet proposes the next placement. The controller checks geometry and static equilibrium for the assembly after that placement. Mixed DPOP learns preferences from checked training attempts. An optional recipe bank proposes previously checked moves that the controller checks again on the new assembly.

## Frozen DPOP release

To recover the 9 December 2026 generator, check out the `dpop-release-20261209` tag and install its pinned assets.

```bash
git switch --detach dpop-release-20261209
git lfs pull
bash scripts/install_runtime.sh
```

The tag pins the exact generator source, default search settings, environment lock, and eight LFS archive parts. The [runtime guide](runtime_bundle/README.md) gives the inference command and recipe options.

## Research snapshot · 11 December 2026

- [ICML 2027 draft](paper/icml2027_physbrick/main.tex) with its bibliography and conference styles. Build it from its directory with `latexmk -pdf main.tex`.
- [Results and evidence](results/README.md) for the registered DPOP confirmation, OPSD development, and the BrickNet 4B evaluation.
- [Research entry points and inputs](docs/research.md) for OPSD, release-aware generation and training, and the experience pilots.

## Start with the CPU example

From the repo root with Python 3.11:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python examples/physics_demo.py
.venv/bin/python -m pytest -q
```

The authored example uses a synthetic two-body cantilever. The 2 cm case passes and the 4 cm case fails under the declared joint limits. It exercises the same equilibrium solver used during generation and needs no model weights, CAD downloads, or research data.

## Run the bundled generator

The model weights, adapter, checked recipe bank, and CAD and physics assets are tracked with Git LFS. From the repo root with Git LFS installed:

```bash
git lfs pull
bash scripts/install_runtime.sh
```

See the [runtime guide](runtime_bundle/README.md) for CUDA setup, caption-to-CAD examples, and recipe modes. Transfer the BrickNet dataset separately for data-dependent training or evaluation.

## Where to develop

| Area | Entry point |
| --- | --- |
| Geometry and load checks | [Framed geometry](experiments/framed_experience/world.py), [checker interface](src/e2brick_plus/thesis_physics.py), [equilibrium solver](src/e2brick_plus/future_mechanics.py) |
| Caption-to-CAD generation | [Generation CLI](experiments/briconstrain_20261207/generate.py), [decoder](experiments/briconstrain_20261207/decoding.py), [checked controller](experiments/briconstrain_20261207/controller.py) |
| Experience learning | [Preference pair construction](experiments/physbrick_week2/stage21_build_dataset.py), [Mixed DPOP training](experiments/physbrick_week2/stage23b_train_mid.py) |
| Saved procedure reuse | [Procedure bank](experiments/briconstrain_20261207/procedure_bank.py), [checked retrieval](experiments/briconstrain_20261207/checked_memory.py) |
| Research evaluation | [Confirmation runners](experiments/physbrick_week3), [two-view scoring](experiments/briconstrain_20261207/visual_scores.py) |

## Research environment and assets

The research launcher runs from the repo root and uses a Python 3.11 environment named `.venv_stage4`. [requirements-stage4.lock](requirements-stage4.lock) describes the original Linux CUDA 12.8 setup. The core Python package and the pinned [BrickNet source](vendor/BrickNet) are installed with relative paths.

The frozen generator uses `dpop_mixed_mid` at update 150, with four proposal draws at the empty start and two on later steps.

The runtime bundle supplies the generator weights and the assets for catalogue search, recipe retrieval, and rendering. The [runtime guide](runtime_bundle/README.md#optional-visual-scoring) lists the public checkpoints for optional visual scoring.

The confirmation runners expect the exact paths and hashes in [the frozen manifest](experiments/physbrick_week3/week3_common.py). Those inputs and the registered evaluation cohort belong to the research checkout. Use an authored or approved development fixture when testing changes in this repo. The CPU example above is the supported clean-clone check.

BrickNet is vendored at commit `c7e039ba6ef0e984cc47f94295dcf117524fe924`. Its [MIT license](vendor/BrickNet/LICENSE) applies to that dependency.

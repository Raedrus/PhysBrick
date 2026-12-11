# PhysBrick Week 3 · Single-Shot Sealed Confirmation Protocol & Execution Plan (Rev. 2)

**Date:** 9 December 2026 (Revised after pre-unsealing technical review)  
**Status:** Stages 3.1–3.4 are complete. Stage 3.4 verified 3,196 registered endpoints and 940 nominal sensitivity replays. The primary verdict was Tier 2, a point-gate pass with inconclusive matched quality. [Consolidated report](../../outputs/thesis_physics/physbrick_week3_confirmation_20261209/REPORT.md) · [Verification](../../outputs/thesis_physics/physbrick_week3_confirmation_20261209/verification.json)  
**Confirmation Cohort:** `outputs/thesis_physics/physbrick_week1_20261208/cohort/confirmation_cohort_SEALED.json` (94 families, accessed under the written Week 3 authorization).  
**Output Directory:** `outputs/thesis_physics/physbrick_week3_confirmation_20261209/`  
**Code Directory:** `experiments/physbrick_week3/`

> **Rev. 2 Changes (Pre-Unsealing Review):** (1) Separated single primary contrast (`dpop_mixed_mid w4r2` minus `base_ref w4`) from key secondary contrasts and required the 95% paired CI lower bound to clear `−.01` for *confirmed matched quality* (distinguishing point-gate pass / inconclusive). (2) Added `load_endpoint_checked` for `FAIL`/`UNKNOWN` resume, locked the `memory_pilot` + `dev_cohort.json` visual-loader contract, expanded Stage 3.0 to test end-to-end interrupt/resume + visual scoring, and bound `stage30_preflight.json` to runner, adapter-config, and scorer hashes. (3) Restricted `native_w4` contrasts to its 2 scheduled arms and decoupled `native_first=True` from `root_select=False` for `fixed_root_w4`. (4) Replaced non-stud-only parameter scaling in Stage 3.3b with true all-joint `strength_scale ∈ {0.5, 1.0, 1.5}` (scaling studs and non-studs uniformly per `articulated_physics.py:102-103`) plus a `friction ∈ {0.25, 0.5, 0.75}` sweep.

---

## 0. Governance Lock, Decision Context, and Hard Rules

### 0.1 Mandatory Authorization Lock (DO NOT BYPASS)
- **Do NOT read, open, print, sample, or run inference on `confirmation_cohort_SEALED.json` until the user explicitly authorizes unsealing in writing AND you pass `--authorize-unseal` on the command line.**
- Stage 3.0 (Runner Implementation & Sealed-Safe Preflight) does **not** touch `confirmation_cohort_SEALED.json` and should be implemented and verified completely **before** unsealing.
- Stages 3.1–3.4 **must immediately abort** if `--authorize-unseal` is not explicitly provided OR if `stage30_preflight.json` is missing, failed, or mismatched on any pinned code/config/scorer hash.

### 0.2 Honest Pre-Unsealing Record (Why We Freeze Here)
Live development tuning on the 50 exposed DEV families is **paused**. On Stage 2.3c (`outputs/thesis_physics/physbrick_startup_width_20261209/stage_dev_eval/REPORT.md`), the frozen candidate **`dpop_mixed_mid` (step 150)** + **`physbrick_w4r2`** (width 4 at empty root, width 2 thereafter):
- **Passed** all stability checks (`100/100` all-prefix `PASS` across `native_w4`, `physbrick_w4r2`, and `physbrick_w4`; `0` offline replay failures across all 1,600 DEV runs; `0` wall-time overruns).
- **Delivered a statistically significant standalone win (`native_w1`):** raised rank-1 joint geometry-and-equilibrium PASS from `52.4%` to `70.2%` (`+17.8 pp`, 95% CI `[+10.6, +24.8]` pp), conditional equilibrium PASS from `73.2%` to `83.9%` (`+10.7 pp`, `[+2.9, +18.8]` pp), second-piece success from `19%` to `41%`, and load-qualified VQAScore from `0.1643` to `0.2266` (`+0.0623`, `[+0.0160, +0.1090]`), also beating `winner_sft_noeos_150` (`+0.0307`, `[+0.0006, +0.0628]`) and `dpop_collision_mid` (`+10.2 pp` joint PASS, `[+4.6, +16.4]` pp).
- **Reduced sensitivity to width narrowing consistently across two independent cohorts:** moving from `w4` to `w4r2` cost `dpop_mixed_mid` `0.0265` less qualified VQA than `base_ref` on reserve (`-0.0067` vs `-0.0332`) and `0.0259` less on DEV (`-0.0075` vs `-0.0334`), while cutting draws `-42%` (`14.86` vs `25.68`), placements `-24%` (`25.89` vs `34.17`), load checks `-17%` (`8.01` vs `9.60`), and elapsed time (`1.494 s` vs `1.638 s`) relative to `base_ref (w4)`.
- **Missed both Stage 2.3c DEV quality gates:** `dpop_mixed_mid (w4r2)` scored `0.4183` qualified VQA (`-0.0141` vs `base_ref w4` `0.4324`, missing the `-0.01` floor `0.4224` by `0.0041`, 95% CI `[-0.0592, +0.0328]`), and `dpop_mixed_mid (w4)` scored `0.4258` vs `0.4324` (`-0.0067`, CI `[-0.0522, +0.0409]`). Both missed gates are recorded permanently; unsealing confirmation is a separate authorized protocol decision, **not** a claim that Stage 2.3c passed its DEV gate.

### 0.3 Relationship to `2026-12-09-physbrick-caption-quality-plan.md`
- The separate follow-up `docs/progress/2026-12-09-physbrick-caption-quality-plan.md` (offline caption-cue check on archived Stage 2.3c reserve slates) is **PAUSED**. Do **not** run live continuation tuning or modify the frozen policy under this protocol.

### 0.4 Single-Shot Irreversibility & Zero-Mutation Rules
1. **Single-shot rule:** Once `--authorize-unseal` is executed, **zero changes** are allowed to model weights, decoding rules, attachment catalog, joint profiles, caps, seeds, or statistical definitions. Every confirmation number is reported verbatim in the thesis and ICML paper regardless of sign or confidence interval width.
2. **Environment rule:** Always execute from `/media/rae/Rae/E2brick+` using the pinned runtime:
   ```bash
   E2_EXTRA_PYTHONPATH="$PWD/experiments/physbrick_week1:$PWD/experiments/physbrick_week2:$PWD/experiments/physbrick_week3" \
     bash experiments/briconstrain_20261207/run.sh <script.py> [args]
   ```
   **Never** run `pip install` or download weights (`HF_HUB_OFFLINE=1` is mandatory).
3. **Resumability rule:** Every script must be safely resumable via `--resume` using `week3_common.load_endpoint_checked(..., mechanics_online=...)` (NEVER `week2.load_endpoint` on `mechanics=False` arms!).
4. **Stop-immediately rule:** Abort on any SHA-256 mismatch, cohort overlap, NaN, count-ceiling exceedance, `checks != 0` in `geom_only_w4`, or offline replay failure in any `mechanics=True` arm.

---

## 1. Pinned Frozen Inputs, Configs, and Scorer Manifest (Exact SHA-256)

Hard-code this complete manifest in `experiments/physbrick_week3/week3_common.py` and assert every SHA-256 before any work runs:

### 1.1 Frozen Data, Models, Adapter Weights, and Adapter Configs

| Key | Role | Path (relative to `/media/rae/Rae/E2brick+`) | Exact SHA-256 |
|---|---|---|---|
| `base_ref_decision` | Frozen reference model (`m_ref = "bricknet_sft"`, official BrickNet-0.6B-SFT) | `outputs/thesis_physics/physbrick_week2_run_20261208/stage20_base/decision.json` | `283330634c22c99e2d7c2282e849d287508079dabb0f6be6e380d4f3b594d0ce` |
| `dpop_mixed_mid_weights` | **Primary frozen DPOP candidate** (step 150, `lambda=1.5`, `lr=1.5e-5`, `(2,2,2,6)`) | `outputs/thesis_physics/physbrick_sweetspot_20261209/stage23b_train_mid/dpop_mixed_mid/step_150/adapter/adapter_model.safetensors` | `f644b9e4b41fc1a7b5af7aa0e5cd3e606f0e7f63997808b10f399f3afd814ee8` |
| `dpop_mixed_mid_cfg` | Adapter config for `dpop_mixed_mid` | `outputs/thesis_physics/physbrick_sweetspot_20261209/stage23b_train_mid/dpop_mixed_mid/step_150/adapter/adapter_config.json` | `2f7dc56e1db0d8855ba09c06d770e6170bd896472df666be3c079d54dfd64c4c` |
| `dpop_collision_mid_weights` | Verified-positive, geometry-negative DPOP ablation (step 150, `(0,0,0,12)`) | `outputs/thesis_physics/physbrick_sweetspot_20261209/stage23b_train_mid/dpop_collision_mid/step_150/adapter/adapter_model.safetensors` | `18ec1cab4485ff621c1b9604d1790817d00bb3c3287a3363443890bf33374125` |
| `dpop_collision_mid_cfg` | Adapter config for `dpop_collision_mid` | `outputs/thesis_physics/physbrick_sweetspot_20261209/stage23b_train_mid/dpop_collision_mid/step_150/adapter/adapter_config.json` | `2f7dc56e1db0d8855ba09c06d770e6170bd896472df666be3c079d54dfd64c4c` |
| `winner_sft_weights` | Archived Winner-SFT control (step 150, `lr=1e-5`, no EOS anchor) | `outputs/thesis_physics/physbrick_dpop_run_20261208/stage22b_train/winner_sft_noeos/step_150/adapter/adapter_model.safetensors` | `cd92c6c36f2249a1a5ee1bb1aee097bdfb7e785d1cf0856e8b76d171610d0976` |
| `winner_sft_cfg` | Adapter config for `winner_sft_noeos_150` | `outputs/thesis_physics/physbrick_dpop_run_20261208/stage22b_train/winner_sft_noeos/step_150/adapter/adapter_config.json` | `d982f43b71facea2644cc3ff5c65ec670a79ef16301a1b9f5a4a186d30d0e7e7` |
| `dpop_eq_mid_weights` | Optional secondary root-routing diagnostic root policy (step 150, `(3,3,6,0)`) | `outputs/thesis_physics/physbrick_sweetspot_20261209/stage23b_train_mid/dpop_eq_mid/step_150/adapter/adapter_model.safetensors` | `45730086fa486edb04e215ef24e3a49961ce324d1916afab7853b46338ce6f39` |
| `dpop_eq_mid_cfg` | Adapter config for `dpop_eq_mid` | `outputs/thesis_physics/physbrick_sweetspot_20261209/stage23b_train_mid/dpop_eq_mid/step_150/adapter/adapter_config.json` | `2f7dc56e1db0d8855ba09c06d770e6170bd896472df666be3c079d54dfd64c4c` |
| `expanded_table` | Full 50,892-family TRAIN attachment table | `outputs/thesis_physics/physbrick_week1_20261208/stage13_attachments/expanded_attachment_table.json` | `23f315dbc972a0dc40c4b263ee72c85489129ecd4ca4cc5718ac978388b42af2` |
| `expanded_profiles` | Full TRAIN joint subtype profiles | `outputs/thesis_physics/physbrick_week1_20261208/stage13_attachments/expanded_joint_profiles.json` | `2e3d82d48d13237e51058098ba86e130c17b5fd4f8277b7ed4ce9c646636a8e9` |
| `retrieval_bank` | Verified 183-family TRAIN procedure bank (Stage 3.3a secondary only) | `outputs/thesis_physics/physbrick_week2_run_20261208/stage24_retrieval/bank.json` | `9dc53eb187716bf9ced0ed370f03b6d704a6b72e09704da7340eba0fd8fa4998` |
| `dev_cohort` | Exposed 50-family DEV cohort (disjointness assertion + Stage 3.0 smoke cases) | `outputs/thesis_physics/physbrick_week1_20261208/cohort/dev_cohort.json` | `8127e4f337687bc9b100bd6e5ead5e2ac12271a61fba70a95d130f19041ed8fe` |
| `train_exclusion` | 144-family DEV + Confirmation exclusion ledger | `outputs/thesis_physics/physbrick_week1_20261208/cohort/train_exclusion_inputs.json` | `67b6a13dedc9c4b4f6bbe76bd79a14e6335872cda5a21432233d5a9c2698dfd1` |

### 1.2 Frozen Decoder, Physics, and Visual Scorer Code & Checkpoints (DO NOT MODIFY)

| Key | Path (relative to `/media/rae/Rae/E2brick+`) | Exact SHA-256 |
|---|---|---|
| `visual_inputs` | `experiments/briconstrain_20261207/visual_inputs.py` | `5521bff92a54fcbdbc9e201e1f4350523de2272af2fbd8afdde32577ce8ec60d` |
| `visual_scores` | `experiments/briconstrain_20261207/visual_scores.py` | `d7acee964ae68d9b2d91834df88c530a2394839dbf3b6727ca03ca7e6849b11e` |
| `stage12_run` | `experiments/physbrick_week1/stage12_run.py` | `c09f32a33c554dc1b514fcba99f2401d11f4ff7437473d45c967438f9310bc63` |
| `decoding` | `experiments/briconstrain_20261207/decoding.py` | `a44726002bb9d182b04ec788644a0f4c6a09d4ba93ea737bb8525b9e226f69fd` |
| `controller` | `experiments/briconstrain_20261207/controller.py` | `b1b7412511193dd5383b57bc0b5476d2a8d656ba5f9db69d4b3d5131b35d400e` |
| `articulated_physics` | `src/e2brick_plus/articulated_physics.py` | `5f99ac6e0a2a27674f840448b20165d2ab45b399fab3532cbc186fbb78738956` |
| `future_mechanics` | `src/e2brick_plus/future_mechanics.py` | `e5b6904276f9b0618f99a077b191e9a7b4f82b5fd28478e9a86e9dae81082708` |
| `checker_profile` | `data/physical_properties/bricknet_training_cog_v3/checker_profile.json` | `14de7aa95e4c90dc6d50394c576f38988a68fd586d60822995bbc9ae2d1d14aa` |

**Pinned Frozen Visual Scorer Checkpoints (`visual_scores.MODELS`, assert local snapshot paths exist in Stage 3.0):**
- `siglip`: `google/siglip2-giant-opt-patch16-384` @ `a713301b217d38485fb2204c808367d10bc3cc40`
- `vqa`: `Qwen/Qwen2-VL-7B-Instruct` @ `eed13092ef92e448dd6875b2a00151bd3f7db0ac`
- `dino`: `facebook/dinov2-base` @ `f9e44c814b77203eaa57a6bdbbd535f21ede1415`

**Frozen Inference Ceilings (`week2.LIMITS` / `stage12_run.LIMITS`):**
- `depth_limit = 12` parts, `draw_limit = 48` native candidate draws, `placement_limit = 48` placements, `check_limit = 48` online physics checks, `geometry_limit = 512` geometry calls, `seconds = 120` wall seconds per run, `seeds = (0, 1)` (`94 × 2 = 188` runs/arm), `record_draws = True`, `full_slates = True`.
- **Model loading:** Always use `stage22b_common.load_merged_model(reference, adapter)` (`.merge_and_unload()`, BF16, kept VRAM-resident across all arms in a block).

---

## 2. Step-by-Step Execution Plan

### Stage 3.0 · Runner Implementation & End-to-End Sealed-Safe Preflight (RUN BEFORE UNSEALING)
**Goal:** Build `experiments/physbrick_week3/` completely and test generation, interrupt/resume, visual scoring, `FAIL`/`UNKNOWN` reload, `fixed_root` proposal parity, and uniform capacity/friction scaling without ever touching `confirmation_cohort_SEALED.json`.

1. Create `experiments/physbrick_week3/week3_common.py`:
   - Define `OUT = Path("outputs/thesis_physics/physbrick_week3_confirmation_20261209")` and `SEALED = Path("outputs/thesis_physics/physbrick_week1_20261208/cohort/confirmation_cohort_SEALED.json")`.
   - Implement `verify_frozen_manifest()`: asserts `week2.require_reference() == "bricknet_sft"`, asserts every SHA-256 in Tables 1.1 and 1.2 matches disk, and asserts all 3 `visual_scores.checkpoint(m)` local snapshot directories exist and match `visual_scores.MODELS`.
   - Implement `runner_hashes()`: computes SHA-256 of every `experiments/physbrick_week3/*.py` script (`week3_common.py`, `test_stage30_preflight.py`, `stage31_primary.py`, `stage32_baselines.py`, `stage33_secondary.py`, `stage34_finalize.py`).
   - Implement `require_preflight_receipt()`: asserts `OUT / "stage30_preflight.json"` exists, `passed == True`, and its recorded `manifest_sha256`, `runner_sha256`, and `scorer_models` exactly match the live workspace. Call this at the top of Stages 3.1–3.4!
   - Implement `load_endpoint_checked(path, case, seed, *, mechanics_online: bool)`:
     - Replaces `week2.load_endpoint` so `mechanics=False` resumes **never** crash on nonempty `FAIL`/`UNKNOWN` endpoints.
     - Reads JSON, asserts `(row["family"], row["caption"], row["seed"]) == (case["family"], case["caption"], seed)`, calls `week2.recount(row)`, asserts `len(row["replay"]) == row["depth"]`.
     - If `row["depth"] == 0`: asserts `not path.with_suffix(".ldr").exists()` and `row["offline_audit"]["status"] == "EMPTY"`.
     - If `row["depth"] > 0`: asserts `path.with_suffix(".ldr").is_file()`;
       - if `mechanics_online`: asserts `row["offline_audit"]["status"] == "PASS"` and every `r["load"]["status"] == "PASS"` in `row["replay"]`;
       - if `not mechanics_online`: asserts `row["checks"] == 0`, `row["offline_audit"]["status"] in ("PASS", "FAIL", "UNKNOWN")`, and if `status != "PASS"` asserts `"offline_geometry"` is present with `calls == row["depth"]`.
     - Returns `row`.
   - Implement `load_sealed_cohort(authorize_unseal: bool, *, out_dir: Path)`:
     - If `not authorize_unseal`: immediately raise `PermissionError("Confirmation cohort is SEALED. Pass --authorize-unseal only after explicit user/advisor sign-off.")`.
     - Read `SEALED` and assert:
       - `len(cases) == 94` and unique `family` IDs;
       - `sealed_families.isdisjoint(dev_families)` and `sealed_families | dev_families == set(read(EXCLUSION)["family_ids"])` (`144`);
       - `0` overlap with `fit_audit.json["fit_families"]` (50,892 TRAIN families), `stage20_base/harvest_cohort.json`, `stage20_base/reserve_pool.json`, and `stage24_retrieval/bank.json` (183 retrieval families).
     - Write immutable `OUT / "unseal_receipt.json"` once with UTC timestamp, SHA-256 of `SEALED`, family count (`94`), and overlap assertions (`0`).
   - Implement `run_interleaved_block(out_root, cohort_path, reference, deck_specs, policies, models, *, cohort_role="sealed_confirmation_94", seeds=(0, 1))`:
     - **Explicit decoupled `deck_specs` tuple:** `(regime_name, arm_name, mode, width, root_width, native_first, root_select, mechanics, bank_or_none)`.
       - **CRITICAL RULE:** `native_first` is passed **explicitly** (never inferred from `root_select`!). Every catalog arm (`physbrick_w4`, `physbrick_w4r2`, `geom_only_w4`, **`fixed_root_w4`**) **MUST set `native_first=True`** so `decoding.py:60` never sets `constrained=True` (`min(limit, 2)`, `lines=1`).
     - **CRITICAL VISUAL-LOADER CONTRACT (`visual_inputs.py:42-83`):** Inside each regime folder `out_root / regime_name`, save the cohort copy as **`dev_cohort.json`** (NEVER `confirmation_cohort.json`, which triggers the legacy 5-arm confirmation branch in `visual_inputs.py:76`!) and save endpoints under `memory_pilot/<arm>/<seed>/<id>.json`. Record `"cohort_role": cohort_role` and `"source_cohort_sha256": fingerprint(cohort_path)` inside `registration.json` so provenance is unambiguous without editing frozen `visual_inputs.py`.
     - Interleaves `deck_specs` in cyclic order `offset = (2 * i + seed) % len(deck_specs)` per `(case_index i, seed)`.
     - On existing endpoint, calls `load_endpoint_checked(path, case, seed, mechanics_online=mechanics)` and asserts `(row["arm"], row["adapter"], row["queue_limit"], row["root_queue_limit"], row["native_first"], row["root_select"], row["mechanics_online"])` match the spec before skipping.
     - On new run: calls `policy_for(model, tok, mode, table_data, bank_or_none or {}, seed, pair_menu=pairs, native_first=native_first)` and `generate(case["caption"], draft, policy=menu, seed=seed, mechanics=mechanics, root_select=root_select, pending_requirement=pending, queue_limit=width, root_queue_limit=root_width, record_draws=True, full_slates=True, **LIMITS)`.
     - Stores `native_first=native_first, root_select=root_select, mechanics_online=mechanics` in `result`, calls `week2.recount(result)`, asserts `result["checks"] == 0` when `not mechanics`, and calls `stage12_run.certify(path, state, result, mechanics)`.
   - Implement `score_and_collect_regime(regime_root, arms, *, mechanics_map)`:
     - Calls `stage12_run.evaluate(regime_root, list(arms))` (which invokes `visual_inputs.prepare(..., memory_arms=arms)` and `visual_scores.score`).
     - Reloads every endpoint via `load_endpoint_checked(..., mechanics_online=mechanics_map[arm])`, verifies `endpoint_sha256` against `visual/endpoints.json`, and attaches BOTH:
       - **Unqualified (`raw_*`):** `raw_vqa`, `raw_siglip`, `raw_dino` (0.0 only if empty / missing image; also report `*_available` mean over non-empty builds).
       - **Load-qualified (`checked_*`):** `checked_vqa`, `checked_siglip`, `checked_dino` — equal to the visual score iff `offline_audit["status"] == "PASS"`, and **`0.0` for every `FAIL`, `UNKNOWN`, and `EMPTY` build**.
     - Computes all Stage 2.3c metrics (`all_prefix_pass`, `empty_start`, `second_piece`, `checked_parts`, `first_proposal_geom_pass`, `first_proposal_eq_pass`, `first_proposal_overall_pass`, `draws`, `model_calls`, `placements`, `checks`, `seconds`, `decoder_seconds`, `load_check_seconds`, `draws_per_part`, `placements_per_part`, `checks_per_part`, `rescue_commits`, `rotated_start_commits`, `pool_exhausted_count`, `eos_rate`, `early_eos_le4_count`) plus `offline_audit` status counts (`PASS`/`FAIL`/`UNKNOWN`/`EMPTY`) and separate `offline_audit` / `offline_geometry` cost sums.
   - Implement `paired_bootstrap_diff(group_a, group_b, key, *, n_boot=10000, seed=20261209)` and `paired_bootstrap_did(a_narrow, a_wide, b_narrow, b_wide, key, *, n_boot=10000, seed=20261209)` using family-clustered resampling (keeping seeds 0 and 1 together for each family).
   - Implement `replay_with_physics_params(program, rotation, *, strength_scale: float = 1.0, friction: float = 0.5)`:
     - Replays every prefix `1..depth` using `e2brick_plus.future_mechanics.evaluate` with `{**thesis_profile(), "strength_scale": strength_scale, "friction": friction}`.
     - **Why `strength_scale` (not only `articulated_force_capacity_n`):** Per `src/e2brick_plus/articulated_physics.py:81-104`, `strength_scale` multiplies **every joint's `lower`/`upper` wrench bounds uniformly across all 5 connector families** (stud `shear_n`/`pullout_n`/`compression_n`/`bend_nm`/`twist_nm` AND non-stud `articulated_force_capacity_n`/`articulated_moment_capacity_nm`), while `friction` controls floor and incidental contact Coulomb friction (`checker_profile.json` baseline: `strength_scale = 1.0`, `friction = 0.5`).

2. Implement **all** runner scripts (`stage31_primary.py`, `stage32_baselines.py`, `stage33_secondary.py`, `stage34_finalize.py`) BEFORE running `test_stage30_preflight.py`, so Stage 3.0 hashes and binds the final frozen runner code!

3. Create and run `experiments/physbrick_week3/test_stage30_preflight.py`:
   - **Test 1 (Manifest & Scorer Pinning):** `verify_frozen_manifest()` passes all 22 file SHA-256 assertions + `require_reference() == "bricknet_sft"` + all 3 local visual scorer snapshot directories.
   - **Test 2 (Legacy Regression Suite):** `test_stage23c.require_tests()` passes.
   - **Test 3 (Seal Lock):** `load_sealed_cohort(authorize_unseal=False)` raises `PermissionError` without reading `SEALED`.
   - **Test 4 (Endpoint Loader on All 4 `geometry_only` States):** Unit-test `load_endpoint_checked(..., mechanics_online=False)` on synthetic/copied fixture endpoints covering `PASS`, `FAIL`, `UNKNOWN`, and `EMPTY` (verifying all 4 reload cleanly when `checks == 0`, while `mechanics_online=True` strictly rejects `FAIL`/`UNKNOWN`).
   - **Test 5 (End-to-End Interrupt/Resume + Full Visual Scoring + `fixed_root` Parity on Exposed DEV Fixture):**
     - Build a tiny 2-case fixture from exposed `DEV` (`P01`, `P02`, seed `0` only) in `OUT/preflight_smoke/` with 3 arms:
       1. `physbrick_w4`: `base_ref`, `catalogue`, `width=4`, `root_width=None`, `native_first=True`, `root_select=True`, `mechanics=True`
       2. `fixed_root_w4`: `base_ref`, `catalogue`, `width=4`, `root_width=None`, **`native_first=True`, `root_select=False`**, `mechanics=True`
       3. `geom_only_w4`: `base_ref`, `catalogue`, `width=4`, `root_width=None`, `native_first=True`, `root_select=True`, **`mechanics=False`**
     - Run case 1 only (`P01`) → stop (simulating interruption) → resume over `[P01, P02]` → assert `P01` reloaded cleanly without re-running (same file mtime/SHA-256) and `P02` completed.
     - Assert `geom_only_w4` had `checks == 0` on both runs, AND assert `fixed_root_w4` produced **byte-identical `proposal_batch` draws** to `physbrick_w4` on every shared `(prefix, width)` (proving `decoding.py:60` stayed `constrained=False`!).
     - Run the full `score_and_collect_regime` visual pipeline for `siglip`, `vqa`, and `dino` in `OUT/preflight_smoke/`. The frozen visual loader requires both seed slots. Fill the seed-1 slot with a copy of the seed-0 output in this temporary scoring fixture. Include synthetic audit rows to verify `checked_vqa == checked_siglip == checked_dino == 0.0` on `FAIL`, `UNKNOWN`, and `EMPTY`.
     - Remove `OUT/preflight_smoke/` after all assertions pass.
   - **Test 6 (All-Joint `strength_scale` & `friction` Replay Verification):**
     - Call `articulated_joint(...)` directly on a stud edge and a non-stud edge at `strength_scale=1.0` and `0.5`, asserting BOTH stud bounds and non-stud bounds scale by exactly `0.5×`.
     - Run `replay_with_physics_params(..., strength_scale=1.0, friction=0.5)` on 2 archived Stage 2.3c DEV endpoints (`P01.json`, `P02.json`) and assert 100% status/depth parity with stored `offline_audit`, plus valid verdicts at `strength_scale ∈ {0.5, 1.5}` and `friction ∈ {0.25, 0.75}`.
   - **Test 7 (Bootstrap Linearity & Reproducibility):** Verify `paired_bootstrap_diff` and `paired_bootstrap_did` on deterministic synthetic arrays.
   - Save `OUT / "stage30_preflight.json"` containing `passed: True`, `confirmation_access: "NONE_IN_THIS_EXECUTION"`, `manifest_sha256`, `runner_sha256`, and `scorer_models`.

**Gate 3.0:** All 7 preflight tests must pass. **STOP here and wait for explicit written user/advisor authorization before running Stage 3.1.**

---

### Stage 3.1 · Primary 2×2 Policy-by-Width Confirmation (752 Runs — REQUIRES `--authorize-unseal`)
**Script:** `experiments/physbrick_week3/stage31_primary.py --authorize-unseal [--resume]`  
**Output:** `outputs/thesis_physics/physbrick_week3_confirmation_20261209/stage31_primary/`

1. Call `verify_frozen_manifest()`, `require_preflight_receipt()`, and `load_sealed_cohort(authorize_unseal=args.authorize_unseal)`.
2. Run **one single interleaved block** over all `94` confirmation families × `2` seeds (`752` runs; 2 merged BF16 models VRAM-resident ~3.5 GB):
   - `(physbrick_w4, base_ref)`: `catalogue`, `width=4`, `root_width=None`, `native_first=True`, `root_select=True`, `mechanics=True`
   - `(physbrick_w4r2, base_ref)`: `catalogue`, `width=2`, `root_width=4`, `native_first=True`, `root_select=True`, `mechanics=True`
   - `(physbrick_w4, dpop_mixed_mid)`: `catalogue`, `width=4`, `root_width=None`, `native_first=True`, `root_select=True`, `mechanics=True`
   - `(physbrick_w4r2, dpop_mixed_mid)`: `catalogue`, `width=2`, `root_width=4`, `native_first=True`, `root_select=True`, `mechanics=True`
3. Release GPU decoder models, run `score_and_collect_regime` for `physbrick_w4` and `physbrick_w4r2`. Assert `0` offline replay failures and exact `endpoint_sha256` matches.
4. Compute and save `stage31_primary/results.json` and `stage31_primary/REPORT.md` using **10,000 family-clustered bootstrap resamples (`94` families, seeds 0 & 1 grouped, seed `20261209`)**:
   - **Single Primary Contrast:**
     - `primary_combined_frontier`: **`dpop_mixed_mid (physbrick_w4r2)` minus `base_ref (physbrick_w4)`** on `checked_vqa`, `checked_siglip`, `checked_dino`, `all_prefix_pass`, `draws`, `placements`, `checks`, `seconds`, `placements_per_part`, `checks_per_part`, `first_proposal_overall_pass`, `first_proposal_eq_pass`.
   - **Key Secondary Contrasts (Stage 3.1):**
     1. `width_by_policy_interaction_did` *(key secondary)*: `[dpop_mixed_mid(w4r2) − dpop_mixed_mid(w4)] − [base_ref(w4r2) − base_ref(w4)]`
     2. `width_effect_reference`: `base_ref(w4r2) − base_ref(w4)`
     3. `width_effect_dpop`: `dpop_mixed_mid(w4r2) − dpop_mixed_mid(w4)`
     4. `policy_effect_w4r2`: `dpop_mixed_mid(w4r2) − base_ref(w4r2)`
     5. `policy_effect_w4`: `dpop_mixed_mid(w4) − base_ref(w4)`
   - **Pre-Registered 3-Tier Reporting Rule (Strict — Zero Spin):**
     Let $\Delta_{\mathrm{VQA}}$ and $[\mathrm{CI}_{\mathrm{lo}}, \mathrm{CI}_{\mathrm{hi}}]$ be the paired difference and 95% family-bootstrap CI for `dpop_mixed_mid(w4r2) − base_ref(w4)` on `checked_vqa`. Let `stability_ok` be (`all_prefix_pass(dpop w4r2) >= all_prefix_pass(ref w4) - 0.02` AND `0` offline replay failures), `costs_ok` be (mean `draws`, `placements`, `checks`, and `seconds` each strictly lower for `dpop w4r2` than `ref w4`), and `same_width_ok` be (`checked_vqa(dpop w4r2) > checked_vqa(ref w4r2)`):
     - **Tier 1 — Confirmed Matched-Quality Search Reduction:** `stability_ok`, `costs_ok`, `same_width_ok`, `Δ_VQA >= -0.01`, **AND `CI_lo >= -0.01`**.
     - **Tier 2 — Point-Gate Pass / Inconclusive Matched Quality:** `stability_ok`, `costs_ok`, `same_width_ok`, `Δ_VQA >= -0.01`, **AND `CI_lo < -0.01`**. Report the point-gate pass and measured cost reductions, and explicitly classify the matched-quality claim as **inconclusive**.
     - **Tier 3 — Quality Miss / Pareto Trade-Off:** Any of `stability_ok`, `costs_ok`, `same_width_ok`, or `Δ_VQA >= -0.01` fails. Report the exact measured Pareto trade-off and all CIs verbatim without revising margins.

**Expected runtime on RTX 4090:** ~22–28 minutes.

---

### Stage 3.2 · Required ICML Main-Table Baselines & Post-Training Ablations (2,068 Runs — REQUIRES `--authorize-unseal`)
**Script:** `experiments/physbrick_week3/stage32_baselines.py --authorize-unseal [--resume]`  
**Output:** `outputs/thesis_physics/physbrick_week3_confirmation_20261209/stage32_baselines/`

The frozen command above records the original execution. The [artifact-only recovery](#4-post-unseal-parity-recovery-proposed) completed under explicit authorization. [Recovered results](../../outputs/thesis_physics/physbrick_week3_confirmation_20261209/stage32_baselines/REPORT.md)

Call `verify_frozen_manifest()`, `require_preflight_receipt()`, and `load_sealed_cohort(authorize_unseal=args.authorize_unseal)`. Run in **two clean interleaved sub-blocks**:

1. **Sub-Block 3.2a — Standalone Native Block (`1,128` runs, 4 merged models VRAM-resident ~7 GB):**
   - `native_w1` (`mode="native"`, `width=1`, `root_width=None`, `native_first=False`, `root_select=False`, `mechanics=True`): `base_ref`, `winner_sft_noeos_150`, `dpop_collision_mid`, `dpop_mixed_mid` (`752` runs).
   - `native_w4` (`mode="native"`, `width=4`, `root_width=None`, `native_first=False`, `root_select=False`, `mechanics=True`): `base_ref`, `dpop_mixed_mid` (`376` runs).
   - Score via `score_and_collect_regime`.
   - **Matched contrasts (exact deck parity):**
     - On **`native_w1`** (4 arms scheduled): report paired family-bootstrap CIs for `dpop_mixed_mid` minus `base_ref`, `winner_sft_noeos_150`, and `dpop_collision_mid`.
     - On **`native_w4`** (2 arms scheduled): report ONLY the scheduled paired contrast **`dpop_mixed_mid` minus `base_ref`**!

2. **Sub-Block 3.2b — Inference Controls & Matched Post-Training Ablations (`940` runs, 3 merged models VRAM-resident ~5 GB):**
   - `(geom_only_w4, base_ref)`: `catalogue`, `width=4`, `root_width=None`, `native_first=True`, `root_select=True`, **`mechanics=False`** (assert `checks == 0` on all 188 runs; independent offline all-prefix mechanics replay reports `PASS`/`FAIL`/`UNKNOWN`/`EMPTY`, equilibrium failure rate among geometry-valid builds, `raw_*` vs `checked_*` visual scores, and separate online vs offline costs).
   - `(fixed_root_w4, base_ref)`: `catalogue`, `width=4`, `root_width=None`, **`native_first=True`, `root_select=False`**, `mechanics=True` (isolates root-frame selection cleanly without altering `decoding.py:60` proposal generation; assert identical `proposal_batch` draws on shared `(prefix, width)` against Stage 3.1 `base_ref (physbrick_w4)`!).
   - `(physbrick_w4, winner_sft_noeos_150)`: `catalogue`, `width=4`, `root_width=None`, `native_first=True`, `root_select=True`, `mechanics=True`.
   - `(physbrick_w4r2, dpop_collision_mid)`: `catalogue`, `width=2`, `root_width=4`, `native_first=True`, `root_select=True`, `mechanics=True`.
   - `(physbrick_w4, dpop_collision_mid)`: `catalogue`, `width=4`, `root_width=None`, `native_first=True`, `root_select=True`, `mechanics=True`.
   - Score via `score_and_collect_regime`. Cross-compare against Stage 3.1's `base_ref (physbrick_w4)` and `dpop_mixed_mid (physbrick_w4, w4r2)` via paired family-bootstrap CIs (explicitly flagging cross-block wall-clock timing as descriptive while within-block Stage 3.1 timing is interleaved).

**Expected runtime on RTX 4090:** ~55–70 minutes across both sub-blocks.

---

### Stage 3.3 · Secondary Thesis & Paper Analyses (RUN ONLY AFTER STAGES 3.1 & 3.2 COMPLETE)
**Script:** `experiments/physbrick_week3/stage33_secondary.py --authorize-unseal [--resume] [--include-root-routing]`  
**Output:** `outputs/thesis_physics/physbrick_week3_confirmation_20261209/stage33_secondary/`

Explicitly labeled **SECONDARY** in all outputs and reports:

1. **3.3a · Thesis §3.2.2 Same-Policy Procedure Retrieval Check (`376` runs):**
   - Load `stage24_retrieval/bank.json` (183 TRAIN families; assert exact SHA-256 and `0` overlap with `confirmation_cohort_SEALED.json`).
   - Run `dpop_mixed_mid` (`width=4`, `root_width=None`, `native_first=True`, `root_select=True`, `mechanics=True`) interleaved with `retrieval_one_step` (`mode="one_step"`) and `retrieval_sequence` (`mode="sequence"`).
   - Compare against Stage 3.1's `dpop_mixed_mid (physbrick_w4)` (`retrieval_off`): committed retrievals, `checked_vqa`, `checks`, `placements`, and `seconds` with 95% family-bootstrap CIs.

2. **3.3b · All-Joint Connector Capacity (`strength_scale`) & Contact Friction Sensitivity Replay (CPU-only, `0` GPU calls, ~8–12 min):**
   - Replay every nonempty endpoint from Stage 3.1 (4 arms) and Stage 3.2b `geom_only_w4` across two 1D sweeps around the nominal profile (`strength_scale = 1.0`, `friction = 0.5`):
     - **Uniform all-connector capacity sweep (`strength_scale ∈ {0.5, 1.0, 1.5}`, `friction = 0.5`):** uniformly scales **all 5 joint families** (stud `shear/pullout/compression/bend/twist` + hinge/axle/ball/fixed capacities) via `articulated_physics.py:102-103`.
     - **Contact friction sweep (`friction ∈ {0.25, 0.5, 0.75}`, `strength_scale = 1.0`):** tests sensitivity to uncalibrated floor/incidental friction while holding connector capacities fixed.
   - **Mandatory parity assertion:** At `(strength_scale=1.0, friction=0.5)`, every endpoint's replayed status (`PASS`/`FAIL`/`UNKNOWN`) and `first_failing_depth` must match its stored `offline_audit` 100%.
   - Report all-prefix `PASS`, `FAIL`, `UNKNOWN`, and `EMPTY` counts per arm and parameter setting in `physics_sensitivity.json` and `REPORT.md`.

3. **3.3c · Optional Two-Checkpoint Root-Routing Diagnostic (`188` runs, only if `--include-root-routing` is passed):**
   - Run `route_eq0_coll1` (`dpop_eq_mid` at `depth == 0`, `dpop_collision_mid` at `depth >= 1`) on `native_w1`; compare against Stage 3.2a `dpop_collision_mid` and `dpop_mixed_mid`.

4. **3.3d · Blinded 20-Family Caption-Feature Audit Packet & Qualitative CAD Contrast Exports (CPU-only):**
   - Select 20 confirmation families deterministically by `sha256("physbrick-week3-blind-audit-v1/" + family)[:20]`.
   - Copy front/back PNG renders for seed `0` of 5 arms (`native_w4 base_ref`, `geom_only_w4`, `base_ref physbrick_w4`, `dpop_mixed_mid physbrick_w4r2`, `dpop_mixed_mid physbrick_w4`) into `stage33_secondary/blind_audit/renders/` using randomized per-family anonymous codes (`A..E`), writing `grading_sheet.csv` (blinded) and `blind_audit_key.json` (kept separate until human grading finishes).
   - Export `stage33_secondary/qualitative_contrasts/`: select the top 4 confirmation runs (deterministic tie-break by family ID) where `geom_only_w4` has `offline_audit.status == "FAIL"` (`reason == "equilibrium_infeasible"`, `depth >= 4`) while `dpop_mixed_mid (physbrick_w4r2)` has `offline_audit.status == "PASS"` (`depth >= 4`) and higher `checked_vqa`. Export both `.ldr` files, front/back PNGs, caption, failing depth, and connection load receipt for Figure 1 / Figure 4.

---

### Stage 3.3 post-unseal accounting addendum

The frozen Stage 3.3 run saved all 376 retrieval endpoints and all three visual score tables. Its summary stopped when `committed_sources` encountered `C85`, seed 1, in the sequence arm. The saved `linked_memory` event contains one donor and two accepted actions, each with geometry and load PASS. The original helper expects one source token per action.

For the artifact-only recovery, count a committed `linked_memory` event as `len(event["actions"])` placements in the source tally. Count its donor-backed retrieval commit once. Verify the action and receipt pairs, and apply the count only to the summary representation. Preserve the saved programs, scores, traces, costs, and runner hashes. Reuse the registered sensitivity and export procedures on saved data. The consolidated finalizer requires the recovery receipt linking the original failure log, saved artifact hashes, and derived outputs. [Recovery program](../../experiments/physbrick_week3_recovery/recover_stage33.py) · [Original Stage 3.3 log](../../outputs/thesis_physics/physbrick_week3_confirmation_20261209/stage33_secondary.log)

The recovery completed on the 376 saved retrieval endpoints and cached scores. All 940 nominal sensitivity replays matched. The 20-family blinded grading packet and four registered CAD contrasts were exported. Stage 3.4 used the occurrence-aware parity receipt and the Stage 3.3 recovery receipt. [Stage 3.3 report](../../outputs/thesis_physics/physbrick_week3_confirmation_20261209/stage33_secondary/REPORT.md) · [Stage 3.3 recovery receipt](../../outputs/thesis_physics/physbrick_week3_confirmation_20261209/stage33_secondary/summary_recovery.json) · [Stage 3.4 finalizer](../../experiments/physbrick_week3_recovery/finalize_saved_stage34.py)

### Stage 3.4 · Master Verification, Audit Packaging, and LaTeX Table Export
**Script:** `experiments/physbrick_week3/stage34_finalize.py --authorize-unseal`  
**Output:** `outputs/thesis_physics/physbrick_week3_confirmation_20261209/REPORT.md`, `verification.json`, `tables_icml.tex`

The frozen finalizer shares the original Stage 3.2 parity helper. The proposed recovery carries a separately verified parity receipt into an artifact-only finalization step.

1. Re-verify every single run across Stages 3.1, 3.2a, 3.2b, and 3.3a:
   - Exact run counts: `752` (Stage 3.1) + `1,128` (Stage 3.2a) + `940` (Stage 3.2b) + `376` (Stage 3.3a) = **`3,196` core confirmation runs** (plus `188` if 3.3c enabled).
   - `0` offline replay failures across all `3,008` `mechanics=True` runs; `checks == 0` across all `188` `geom_only_w4` runs; `0` count-ceiling violations; exact proposal-batch parity on shared prefixes between `fixed_root_w4` and `base_ref (physbrick_w4)`; exact `(1.0, 0.5)` parity in Stage 3.3b sensitivity replay; exact `stage30_preflight.json` hash binding and `unseal_receipt.json` verification.
2. Write `verification.json`, consolidated `REPORT.md` (with cleanly separated Primary Tier Verdict, Key Secondary Contrasts, Main-Table Baselines, and Secondary Thesis/Sensitivity sections), and `tables_icml.tex`.
3. **Hard Stop:** Zero modifications after Stage 3.4 completes. Add one dated row to `docs/THESIS_PROGRESS.md` linking `outputs/thesis_physics/physbrick_week3_confirmation_20261209/REPORT.md`.

---

## 3. Command Summary for the Execution Agent

These commands record the Rev. 2 execution. Section 4 and the Stage 3.3 accounting addendum document the artifact-only recovery and finalization used to complete it.

```bash
# Step A (SAFE BEFORE UNSEALING — builds & verifies all runners, resume, scoring, fixed_root parity, and scaling):
E2_EXTRA_PYTHONPATH="$PWD/experiments/physbrick_week1:$PWD/experiments/physbrick_week2:$PWD/experiments/physbrick_week3" \
  bash experiments/briconstrain_20261207/run.sh experiments/physbrick_week3/test_stage30_preflight.py

# =========================================================================
# STOP HERE UNTIL EXPLICIT USER / ADVISOR WRITTEN UNSEALING AUTHORIZATION!
# =========================================================================

# Step B (Stage 3.1 — Primary 2x2 factorial, 752 runs, ~25 min):
E2_EXTRA_PYTHONPATH="$PWD/experiments/physbrick_week1:$PWD/experiments/physbrick_week2:$PWD/experiments/physbrick_week3" \
  bash experiments/briconstrain_20261207/run.sh experiments/physbrick_week3/stage31_primary.py --authorize-unseal

# Step C (Stage 3.2 — Standalone + Baselines + Ablations, 2,068 runs, ~65 min):
E2_EXTRA_PYTHONPATH="$PWD/experiments/physbrick_week1:$PWD/experiments/physbrick_week2:$PWD/experiments/physbrick_week3" \
  bash experiments/briconstrain_20261207/run.sh experiments/physbrick_week3/stage32_baselines.py --authorize-unseal

# Step D (Stage 3.3 — Secondary Retrieval + All-Joint Capacity/Friction Sensitivity + Blind Audit & CAD, ~22 min):
E2_EXTRA_PYTHONPATH="$PWD/experiments/physbrick_week1:$PWD/experiments/physbrick_week2:$PWD/experiments/physbrick_week3" \
  bash experiments/briconstrain_20261207/run.sh experiments/physbrick_week3/stage33_secondary.py --authorize-unseal

# Step E (Stage 3.4 — Final Verification & ICML LaTeX Table Export, ~1 min):
E2_EXTRA_PYTHONPATH="$PWD/experiments/physbrick_week1:$PWD/experiments/physbrick_week2:$PWD/experiments/physbrick_week3" \
  bash experiments/briconstrain_20261207/run.sh experiments/physbrick_week3/stage34_finalize.py --authorize-unseal
```

For an infrastructure interruption, the original `--resume` path validates saved endpoints. The Stage 3.2 assertion is a reproducible validation failure, so its recovery path is specified below. Preserve all archived outputs.

## 4. Post-unseal parity recovery (proposed)

This addendum records a post-unseal analysis correction. It preserves the original failed assertion and the completed Stage 3.1 Tier 2 verdict. The correction concerns the representation of repeated proposal receipts. All registered arms, checkpoints, settings, physical checks, costs, scoring, bootstrap definitions and thresholds remain in effect. No recovery step is authorized by this addendum. [Trace diagnosis](../../outputs/thesis_physics/physbrick_week3_confirmation_20261209/stage32_baselines/PARITY_DIAGNOSIS.md)

### 4.1 Bind the existing artifacts and validate parity offline

1. After explicit approval to resume, place the artifact-only recovery program outside `experiments/physbrick_week3/`. Record its hash and the approved addendum separately. Verify the existing Stage 3.0 receipt against all 22 inputs and six runners, verify the unseal receipt and both existing stage registrations, and record the Stage 3.1 result hash. The original log, manifests, endpoints, scores, and receipts are immutable inputs to recovery.
2. Require exactly 752 Stage 3.1 endpoints and 2,068 Stage 3.2 endpoints already scored, with one row in each registered arm–family–seed slot. Match endpoint, catalogue, model and scorer identities to the frozen registrations. Check hash, ledger recount, limits, replay receipt integrity and the zero-online-check rule for geometry-only using the existing read-only validators. Verify that saved two-view scores reproduce the saved endpoint scores. Capture an input hash manifest for the saved endpoint JSON, CAD files and visual artifacts before deriving new results. Stop on any missing file or mismatch. A missing endpoint does not authorize generation to fill the slot.
3. On saved ledgers only, pair the 188 fixed-root runs with the 188 root-selection reference runs by exact `(family, seed)`. Preserve the full list of proposal-batch occurrences for each exact `(prefix, width)`, including their indices and ordered draw payloads. Serialize payloads with the frozen comparator’s JSON encoding. Require every occurrence within a key to have identical bytes, including keys exclusive to one arm. Then compare those bytes for every shared key. Require an empty-root width-four comparison for every pair. Retain both counts and ledger occurrences in the receipt and keep all original calls, draws and elapsed times in the metrics.
4. Verify the offline checker on cases with an exact repeat, a conflicting repeat and a conflicting shared key. On the real saved artifacts, reproduce **188 root matches, 919 shared keys, 921 shared occurrences per arm, and zero within-key or cross-arm payload conflicts**. Record the two repeated keys per arm, 78 fixed-root-only keys and 349 root-selection-only keys. Stop on any conflicting payload, missing root comparison or discrepancy. Write a new `stage32_baselines/parity_recovery.json` with these counts, the matched artifact hashes, the recovery program hash and the original assertion location.

### 4.2 Produce the missing Stage 3.2 result package

1. Keep both frozen stage entry points out of this recovery. `stage32_baselines.py` and `stage34_finalize.py` both call the uniqueness-based parity helper. Use an external, CPU-only artifact reader with the existing `collect_block(..., evaluate_visuals=False)`, the frozen decks and the frozen `differences` helper. Leave both generator and visual scorer call paths unused. Reproduce the same Native, inference-control, and cross-block contrasts and the same `results.json` schema from the code after the original Stage 3.2 assertion.
2. Write the missing Stage 3.2 `results.json` and `REPORT.md` once, after the parity receipt and all 2,068 data checks pass. Report `identical_shared_root_control_batches` as **919 distinct shared run-level keys**, with the 921 per-arm shared occurrences and the distinction between key count and logged invocation count in the report and receipt. Verify the saved endpoint, score, and Stage 3.1 result hashes again after publication. Stop if an existing artifact would be overwritten or changed.

### 4.3 Complete only the separately approved remaining scope

- **Stage 3.3.** The 376 registered retrieval endpoints were never generated. A later authorization to complete that registered block allows those new runs once. Any request limited to saved endpoints leaves the retrieval block pending. Nominal sensitivity replay, the capacity/friction sweeps, and the audit exports can be authorized separately from generation and can operate on the saved artifacts. Keep the optional root-routing block omitted. Preserve the original nominal physics parity and stop conditions.
- **Stage 3.4.** After the required Stage 3.3 outputs exist, use the external artifact-only finalization path. Reuse the frozen `verify_block`, `verify_sensitivity`, and table formatting. Recheck parity on the same hashed traces using the occurrence-aware rule and require exact agreement with the recovery receipt and the Stage 3.2 result. Preserve the original 3,196-run accounting and verify all receipts and saved-artifact hashes before writing the consolidated `REPORT.md`, `verification.json`, and `tables_icml.tex`. Link the recovery receipt and preserve the original failure log in the final record. If the retrieval block remains pending, label the package partial and keep the consolidated verification pending.

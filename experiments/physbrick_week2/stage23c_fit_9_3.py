"""Train the registered single-model 9:3 DPOP candidate."""

import argparse

from checked_io import save
from stage22_train import SEED, input_fingerprints, read_anchors, read_pairs, references
from stage22b_train import verify_inputs
from stage23b_train_mid import fit, pools_for
from week2 import FIT, HARVEST, OUT as WEEK2, fingerprint, read, tokenizer_only

OUT = WEEK2.parent / "physbrick_startup_width_20261209"
FIT_9_3 = OUT / "stage_fit_9_3"
ARM = "dpop_unified_9_3"
COUNTS = (2, 0, 1, 9)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    from test_stage23c import require_tests
    require_tests()
    if FIT_9_3.exists() and not args.resume:
        raise FileExistsError("Use --resume for an existing 9:3 fit")
    if (FIT_9_3 / "fit_decision.json").exists():
        return
    reference, hashes = verify_inputs()
    assert reference == "bricknet_sft"
    registration = dict(input_sha256=hashes, preflight_sha256=fingerprint(OUT / "preflight.xml"),
                        sampler={ARM: list(COUNTS)}, seed=SEED, reference=reference, updates=150,
                        lambda_dpop=1.5, lr=1.5e-5)
    path = FIT_9_3 / "registration.json"
    if path.exists():
        assert read(path) == registration
    else:
        save(path, registration)
    tok = tokenizer_only()
    train, val = [read_pairs(tok, HARVEST / f"{split}_pairs.jsonl") for split in ("train", "val")]
    anchors = read_anchors(tok, HARVEST / "train_gt_rows.jsonl")
    eos = [row for _, kind, row in read_anchors(tok, HARVEST / "val_gt_rows.jsonl") if kind == "gt_eos"]
    assert len(eos) == 43 and (FIT / "ref_logps.json").is_file()
    bank = references(None, train, val, tok.eos_token_id, input_fingerprints())
    try:
        result = fit(reference, ARM, train, val, anchors, eos, bank, pools_for(train), registration,
                     out_root=FIT_9_3, counts=COUNTS)
    except RuntimeError:
        failure_path = FIT_9_3 / ARM / "interrupted.json"
        if not failure_path.is_file() or read(failure_path)["reason"] != "NONFINITE_LOSS_OR_GRADIENT":
            raise
        save(FIT_9_3 / "fit_decision.json", dict(fit_9_3_eligible=False, reason="NONFINITE_LOSS_OR_GRADIENT"))
        (FIT_9_3 / "TRAIN_REPORT.md").write_text("The 9:3 training gate failed on a nonfinite update.\n")
        return
    final = result["final"]
    save(FIT_9_3 / "fit_decision.json", dict(fit_9_3_eligible=result["gate"], checkpoint=result["checkpoint"],
                                           checks=result["checks"], final=final))
    (FIT_9_3 / "TRAIN_REPORT.md").write_text(
        "# Stage 2.3c · Single-model 9:3 fit\n\n"
        f"The 150-update training gate {'passed' if result['gate'] else 'failed'}. "
        f"Equilibrium pair accuracy was {final['equilibrium']['pair_accuracy']:.4f} and geometry pair "
        f"accuracy was {final['geometry']['pair_accuracy']:.4f}. Chosen-action NLL was "
        f"{final['val_nll_pos']:.4f}, reference-adjusted chosen-action log-probability changed by "
        f"{final['val_delta_logp_pos']:+.4f} nats, and GT EOS NLL was {final['val_nll_gt_eos']:.4f}.\n")
    print("9:3 training gate", result["gate"], flush=True)


if __name__ == "__main__":
    main()

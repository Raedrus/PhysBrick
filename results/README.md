# PhysBrick results through 11 December 2026

## Registered DPOP confirmation · 9 December

The paired study ran both seeds on 94 families. Mixed DPOP with four root draws and two draws afterward used 12.50 fewer model draws, 5.27 fewer attempted placements, 2.31 fewer online mechanics checks, and 0.495 fewer seconds per run than wide BrickNet-SFT. The nominal all-prefix replay passed 187/188 mixed DPOP runs and 182/188 wide SFT runs. Qualified VQA improved by 0.0113 on the point estimate. The paired 95% interval of [−0.0269, +0.0502] crosses the preregistered −0.01 margin. The registered outcome was Tier 2, with inconclusive matched quality.

- [Primary comparison](dpop-confirmation/primary.md) and [aggregate data](dpop-confirmation/primary.json)
- [Native and matched controls](dpop-confirmation/baseline-controls.md) and [aggregate data](dpop-confirmation/baseline-controls.json)
- [Recipe retrieval and strength/friction analyses](dpop-confirmation/secondary.md) and [aggregate data](dpop-confirmation/secondary.json)
- [Final verification](dpop-confirmation/verification.json), [recovery counts](dpop-confirmation/recovery-summary.json), and [generated LaTeX tables](dpop-confirmation/tables_icml.tex)

The verification covered 3,196 registered runs and 940 matching nominal sensitivity replays. The retrieval comparison recorded one linked recipe commit. Its change in qualified VQA was 0.0005 with a paired interval of [−0.0016, +0.0028]. The published receipts give aggregate counts and hashes. Cohort files, raw runs, and individual grading records are managed in the research checkout.

## Development results · 9–11 December

| Study | Completed result |
| --- | --- |
| 0.6B OPSD | Round 1 completed 5,000 rollouts and 150 updates for OPSD and matched Winner-SFT. The OPSD comparison with pilot Winner-SFT on shared DEV pairs gave −0.0015 checked eight-view VQA [−0.0388, +0.0339]. Round 2 paused at 2,527 of 5,000 rollout pairs before fitting. |
| Release-aware 4B OPSD | Seven of 296 branch outcomes reached a certified endpoint. Zero of 16 TRAIN families supplied distinct certified siblings on both seeds, so the pilot stopped before fitting the adapter. |
| 4B vehicle assembly and release | Deferred wheel search certified upright release for four of four seven-piece chassis. Fixed control and pose/order search each certified zero of four. Whole-caption success was zero in all three arms. The judgments came from digital equilibrium, collision, and dynamics checks. |
| Stock 4B retry diagnostic | Geometry-triggered retries raised complete geometry passes from 1/16 to 3/16, with 0/16 strict releases under both policies. |
| Stock BrickNet 4B Table 3 subset | All 278 eligible official validation captions yielded parseable samples. The original checker flagged 3,144 of 11,610 placements (27.1% pooled). Forty-eight builds were collision-free. Eligibility required at least 16 parts in the reference design. |
| Two-attachment consequence pilot | TRAIN menus covered 96/121 eligible supplied-parts goals. Fifteen families showed opposite determinate outcomes against a gate of 30. Fitting and validation were gated off. |
| Larger-assembly experience pilot | Five of 480 registered source designs and zero of 160 primary receivers passed full nominal replay. All three arms solved the single stress fixture. The experience comparison did not advance. |

Machine-readable development results are available for [OPSD, assembly release and the 4B retry audit](opsd-development.json), [the two experience pilots](experience-development.json), and [the standalone 4B holdout subset](bricknet-4b-table3-subset.json). The 4B holdout subset uses the original eight-view evaluation on longer references. The registered DPOP study uses its own cohort, two-view scores, and prefix mechanics protocol.

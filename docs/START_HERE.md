# Start here (10-minute read)

## What the project does
1. Builds synthetic infarct (late gadolinium) cardiac MRI volumes by inserting real lesion masks into normal hearts and letting a diffusion model (LeFusion) paint the texture, then asks whether adding them improves an nnU-Net infarct segmentation on 20 held-out EMIDEC test patients.
2. Generates region-grounded text reports (every finding sentence ends with a `[region: ...]` tag) with Gemini, and scores them against the expert mask, with a rule-based template and MedGemma-4B as comparisons.
3. Everything is declared before it is run and logged in `experiments/EXPERIMENT_LOG.md`; no number below comes from outside the logs.

## What exists and where
| Item | Where |
|---|---|
| Experiment log (every run, with dates) | `experiments/EXPERIMENT_LOG.md` |
| Declarations and plan | `experiments/EVAL_DECLARATIONS.md`, `experiments/SEGMENTATION_COMPARISON_PLAN.md` |
| Patient-level split (train / test), leakage check | `splits/split_v1.json`, `splits/` |
| Synthetic lesion generation (LeFusion, mask diversity) | `synthetic_generation/` |
| Insert checks, insert list (197 used of 200) | `experiments/validate_full.py`, `experiments/contrast_report.py`, `experiments/insert_list_v2.txt` |
| nnU-Net arms, trainers, Modal launcher | `experiments/nnunet/` |
| Frozen test evaluation script | `experiments/nnunet/evaluate.py` (SHA-256 `cf6860f9...a20e4b4`, see log) |
| Test results: summaries, 18 per-case CSVs with SHA-256 | `experiments/results/` |
| Gemini reports and prompts | `report_generation/` |
| Report scoring (location checks, shuffle chance) | `experiments/score_reports.py`, `experiments/location_check_independent.py` |
| Rule-based report baseline | `experiments/rule_based_report.py` |
| MedGemma-4B outputs (100 records) and counts | `experiments/results/medgemma_100/`, `experiments/medgemma_summary.py` |
| Physician annotation tool | `physician_tool/` |
| Related-work comparison | `docs/how_we_differ.md` |

## Results (each with its log entry)
Arms: 1 = real data; 2 = real + 197 inserts; 3 = real with stronger augmentation. 3 seeds each, 1000 epochs, final checkpoint, 20 test cases of which 13 pathological. Dice is infarct Dice on the 13 pathological cases; intervals are 95% patient-level bootstrap (10,000 resamples) of the mean per-case difference, averaged over seeds. Log: "2026-11-09: test evaluation of the 9 nnU-Net models".

| Comparison | Label-box crop | Centre crop |
|---|---|---|
| **2 vs 1 (primary)** | +0.0376 [+0.0165, +0.0607] | +0.0242 [+0.0034, +0.0454] |
| 3 vs 1 (secondary) | +0.0036 [-0.0102, +0.0173] | -0.0046 [-0.0265, +0.0223] |
| 2 vs 3 (secondary) | +0.0339 [+0.0149, +0.0572] | +0.0287 [+0.0121, +0.0461] |

Reading: arm 2 has higher infarct Dice than arm 1 on the 13 test patients in both crops; the interval excludes 0. Arm 3 vs arm 1: the interval includes 0 in both crops. Arm 2 vs arm 3: higher for arm 2, the interval excludes 0 in both crops.

Mean infarct Dice per arm (mean over seeds): label-box 0.5328 / 0.5704 / 0.5365 (arms 1 / 2 / 3); centre 0.5011 / 0.5253 / 0.4966.

Read the result together with these points:
- Arm 2 has more infarct false positives on normal hearts than arm 1 in the label-box crop (table below).
- Only 13 pathological test patients, one split.
- The generator (LeFusion) weights probably saw the test patients; the inserts themselves contain no test patient.
- Arms 4 and 5 (the brightness control in `experiments/SEGMENTATION_COMPARISON_PLAN.md`) have not been run.
- The interval comes from resampling patients; the variation between the 3 training seeds is not in it (the seed mean is used per case).
- The label-box crop is built from the expert contour, so its Dice is optimistic. The centre crop uses no label information.

Infarct false-positive voxels per normal case (7 normal test cases, mean over seeds; same log entry):

| Crop | Arm 1 | Arm 2 | Arm 3 |
|---|---|---|---|
| Label-box | 4.67 | 33.90 | 9.43 |
| Centre | 28.38 | 34.19 | 8.24 |

Report location scores, "right / checkable" (chance = shuffled pairing, 1000 permutations, in brackets). Log: "two-sided location check, shuffle baseline, rule-based v2, new Gemini reports" (2026-11-03). Checkable means the report names a wall and the slice shown has infarct.

| Source (100 cases) | Two-sided check (primary) | Recall-only check |
|---|---|---|
| Gemini, pinned run | 8/37 = .22 (chance .07) | 21/37 = .57 (chance .30) |
| Rule-based v1 | 4/66 = .06 (.02) | 41/66 = .62 (.26) |
| Rule-based v2 | 65/66 = .98 (.09) | 66/66 = 1.00 (.55) |

The rule-based scores are not independent evidence: v1 on the legacy check is circular (66/66 by construction) and v2 names sectors from the same pixel shares the independent check uses. Wilson intervals on the Gemini counts are wide (for example 24/37 on the legacy check: .49 to .78).

MedGemma-4B zero-shot, Gemini's prompt text, 100 cases (log: "MedGemma-4B zero-shot, all 100 cases"): 25 of 100 hit the 1024-token limit; 7 of 100 name a wall for the infarct; 47 of 100 give a technique line with scanner or sequence detail (regex counts). Its location accuracy was not scored.

## Other limitations
- Synthetic lesion contrast is about 63% of real (+0.146 vs +0.231 on the [-1, 1] scale); the size trend is reversed.
- The AHA orientation (image top = anterior, right = septal) was checked by the author on 5 cases and is not confirmed by a cardiologist. Both location checks depend on it.
- The generated images have no seed and cannot be regenerated; the backup is the only copy.
- The test evaluation was logged after it ran, not before.

## Not done yet
- Predicted-mask report pipeline (plan only: `docs/predicted_mask_pipeline_plan.md`).
- Location correctness of the MedGemma reports against the mask.
- Cardiologist confirmation of the orientation; physician review of reports.
- Arms 4 and 5 (see above); no second dataset; no external validation.
- Modal and Vertex billing totals were not read (costs in the log are estimates).

## How to reproduce
Environment variables (defaults in `config.py`): `EMIDEC_ROOT` (dataset), `FULL_INSERT_DIR` (insert backup), `EXPERIMENT_OUT_DIR` (CSV output, default `$FULL_INSERT_DIR/reports`), `NNUNET_DIR` (default `~/nnunet_work`), `GCP_PROJECT` (Vertex backend), `GEMINI_API_KEY` (API-key backend). Modal account with volume `cardiac-data` and secret `huggingface-secret` (MedGemma). Training needs the EMIDEC data, which is not in the repo.

```
# train 9 models (Modal, L4)
modal run --detach experiments/nnunet/modal_nnunet.py::run_arms --arms 1,2,3 --seeds 0,1,2
# test evaluation (nnU-Net env vars set; test images are opened only with the confirm string)
python experiments/nnunet/evaluate.py dice --arm 1 --seed 0 --split test --crop labelbox --confirm "run on test"
python experiments/nnunet/evaluate.py summary --split test --crop labelbox
# report scoring
python experiments/score_reports.py
# MedGemma
modal run experiments/medgemma_100.py --revision 290cda5eeccbee130f987c4ad74a59ae6f196408
python experiments/medgemma_summary.py experiments/results/medgemma_100
```

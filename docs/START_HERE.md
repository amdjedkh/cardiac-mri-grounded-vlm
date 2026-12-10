# Start here (10-minute read)

## What the project does
1. Builds synthetic infarct (late gadolinium) cardiac MRI volumes by inserting real lesion masks into normal hearts and letting a diffusion model (LeFusion) paint the texture, then asks whether adding them improves an nnU-Net infarct segmentation on 20 held-out EMIDEC test patients.
2. Generates region-grounded text reports (every finding sentence ends with a `[region: ...]` tag) with Gemini, and scores them against the expert mask, with a rule-based template and MedGemma-4B as comparisons.
3. The segmentation test was declared before it ran (`experiments/EVAL_DECLARATIONS.md`) but logged afterwards; the location checks and the MedGemma counts were defined after the outputs were seen. Numbers below come from `experiments/EXPERIMENT_LOG.md` and `experiments/results/`.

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

For scale: the median expert infarct size of the 13 pathological test cases is 759 voxels (range 172 to 2090) in the 72 x 72 x 10 crop (from the `gt_infarct` column of the saved test CSVs; no voxels are lost by either crop).

Per-seed difference in infarct Dice, arm 2 minus arm 1 (13 pathological cases):

| Crop | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| Label-box | +0.0385 | +0.0384 | +0.0359 |
| Centre | +0.0297 | +0.0262 | +0.0166 |

LV, myocardium and MVO Dice, mean +- std over the 3 seeds (descriptive, no declared test). Mean over test cases that have the class in the expert mask; MVO is present in 8 of the 13 pathological test cases; the seed spread is large.

| Crop | Class | Arm 1 | Arm 2 | Arm 3 |
|---|---|---|---|---|
| Label-box | LV | 0.9370 +- 0.0004 | 0.9369 +- 0.0005 | 0.9373 +- 0.0009 |
| Label-box | Myocardium | 0.8504 +- 0.0018 | 0.8489 +- 0.0018 | 0.8513 +- 0.0021 |
| Label-box | MVO | 0.1848 +- 0.0415 | 0.1728 +- 0.0380 | 0.1913 +- 0.0317 |
| Centre | LV | 0.9203 +- 0.0015 | 0.9214 +- 0.0022 | 0.9247 +- 0.0016 |
| Centre | Myocardium | 0.8347 +- 0.0020 | 0.8349 +- 0.0026 | 0.8340 +- 0.0005 |
| Centre | MVO | 0.2095 +- 0.0270 | 0.1899 +- 0.0065 | 0.1655 +- 0.0140 |

Report location scores, "right / checkable" (chance = shuffled pairing, 1000 permutations, in brackets). Log: "two-sided location check, shuffle baseline, rule-based v2, new Gemini reports" (2026-11-03). Checkable means the report names a wall and the slice shown has infarct.

| Source (100 cases) | Two-sided check (primary) | Recall-only check |
|---|---|---|
| Gemini, pinned run | 8/37 = .22 (chance .07) | 21/37 = .57 (chance .30) |
| Rule-based v1 | 4/66 = .06 (.02) | 41/66 = .62 (.26) |
| Rule-based v2 | 65/66 = .98 (.09) | 66/66 = 1.00 (.55) |

The rule-based scores are not independent evidence: v1 on the legacy check is circular (66/66 by construction) and v2 names sectors from the same pixel shares the independent check uses. Wilson intervals on the Gemini counts are wide (for example 24/37 on the legacy check: .49 to .78).

MedGemma-4B zero-shot, Gemini's prompt text, 100 cases (log: "MedGemma-4B zero-shot, all 100 cases"): 25 of 100 hit the 1024-token limit; 7 of 100 name a wall for the infarct; 47 of 100 give a technique line with scanner or sequence detail (regex counts). Its location accuracy was not scored.

## Other limitations
- Synthetic lesion contrast is about 63% of real (+0.146 vs +0.231 on the [-1, 1] scale).
- Insert contrast rises with lesion size across tertiles (0.126, 0.152, 0.160) while real train lesions go the other way (0.251, 0.223, 0.219); log entry "2026-11-02: LeFusion lesion inserts into train normal hearts (insert run v1)", Results.
- **Orientation.** The NIfTI headers are placeholders (the same affine in all 80 train images) and give no orientation. Slice order is supported: in 80 of 80 train cases the LV cavity is larger at the high-index end (median Spearman +0.831), so slice 0 = apex. Left/right (which side the RV is on) is NOT confirmed; the anatomy readings are tentative and lean towards the opposite of the code's assumption (image right = septal). Location scores stay provisional until a clinician checks it. Dice results do not depend on it. Gemini location scores under both orientations: `experiments/orientation_sensitivity.py` (see the log, 2026-12-10).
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

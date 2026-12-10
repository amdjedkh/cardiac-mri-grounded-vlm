# Experiment log

## 2026-11-02: LeFusion lesion inserts into train normal hearts (insert run v1)

### Hypothesis
Real EMIDEC lesion shapes are few (31 distinct shapes among the 54 train pathological cases at footprint IoU 0.6).
Putting real train lesion masks into train NORMAL hearts, with a random angle / width / depth / slice shift, and
letting LeFusion paint the lesion texture, adds new lesion shapes and new heart + lesion combinations. A segmentation
model trained on real + these volumes should then do better on the fixed 20-case test set than one trained on real
data alone. Not tested yet; this entry covers generation and image checks only.

### Settings
- Generator: LeFusion (HINTLab) through `synthetic_generation/modal_lefusion.py::generate_staged`, A100, jump_length 2, jump_n_sample 2 (896-step loop), batch 1.
- No random seed: LeFusion's inference has no seed option, so a rerun gives different pixels. The masks are reproducible
  (builder seed 42, rebuilt byte for byte from the volume inputs, 400 of 400 files identical); the generated images are not.
- Inputs: `synthetic_generation/build_staged_test.py --mode full --per-heart 8`. Crop = bounding box of labels > 0 + 5 px in-plane, all slices; LeFusion pads to 72 x 72 x 10 and rescales to [-1, 1].
- Library: the 54 train pathological lesions. Targets: train normal hearts only. No test-split patient anywhere (checked on the staged lists and on the outputs with `splits/check_split_leakage.py`).
- n = 200 volumes, 25 normal hearts x 8 lesions. Case_N016 excluded: 4 slices, no library lesion could be placed (26 train normals, 25 used). 43 of the 54 library lesions were used, each 1 to 9 times.
- Run as 3 jobs (67 / 67 / 66 volumes). Backup: `~/backups/full_insert_v1/` with SHA256 of every file in a local hash file outside the repo (800 .nii.gz + MANIFEST.json + staged_files.txt).
- Checks: `experiments/validate_full.py` (200 volumes, 0 problems: output image finite, output mask equals the padded input mask, no test patient); `experiments/contrast_report.py`; `experiments/montage.py`.

### Results (contrast = mean lesion - mean healthy wall, [-1, 1] scale)
| set | n | mean | median | min | max |
|---|---|---|---|---|---|
| 200 inserts, infarct + MVO | 200 | +0.146 | +0.139 | +0.030 | +0.275 |
| real train pathological | 54 | +0.231 | +0.220 | +0.099 | +0.556 |
| inserts, infarct voxels only | 200 | +0.149 | +0.146 | +0.030 | +0.278 |
| real, infarct voxels only | 54 | +0.247 | +0.237 | +0.099 | +0.583 |
| inserts, MVO voxels only | 129 | +0.121 | +0.120 | -0.029 | +0.293 |
| real, MVO voxels only | 32 | +0.106 | +0.116 | -0.117 | +0.396 |

- Insert contrast is about 63% of real (0.146 / 0.231). The shortfall is in infarct (0.149 vs 0.247); MVO is close to real.
- 157 of 200 are inside the real range (>= 0.099); 43 are below it; 8 are below 0.05. Nothing was removed.
- By size tertile the inserts get brighter with size (0.126 / 0.152 / 0.160); the real cases go the other way (0.251 / 0.223 / 0.219).
- Mean absolute change outside the lesion, per volume: 0.024 (range 0.020 to 0.028), so LeFusion leaves the rest of the image close to the input but not identical.
- Montages (random 12, faintest 8, brightest 8): the faintest are mostly thin infarct-only lesions, the brightest mostly infarct + MVO.
- jump 5/5 was 2.6x slower with no measurable contrast gain on the 6-volume test.

### Cost and time
- Container time from file times on the volume (CET): job 1 22:02 to 22:34 (33 min), job 2 22:35 to 23:02 (28 min), job 3 rerun 10:14 to 10:41 on 2 Nov (28 min). Sum 89 min.
- Job 2 took 88 min on the local log but its outputs were all written within 28 min; the rest was the local client waiting. The first attempt at job 3 was cancelled after 6 of 66 volumes and the rerun overwrote them (all 66 files carry rerun times). Cause not proven: the pattern fits the laptop sleeping and losing its connection to Modal.
- Estimate at about $2.10/h for an A100-40GB (rate from memory, not checked): about $3.1 for the three useful runs plus $0.2 to $2.1 for the cancelled attempt, so about $3.3 to $5.2. The exact figure is on the Modal billing page.
- Modal billing total = [I will fill in]

### Limitations
- Contrast is about 63% of real, so the lesions are fainter than real ones and the size trend is reversed.
- LeFusion's pretrained weights probably saw the test patients (they were trained on EMIDEC without our split). The inputs are test-free, but the texture model may not be.
- Only 25 hearts and 43 library lesions; the combination count is large but the underlying anatomy and lesion shapes are few.
- Lesions are inserted into normal hearts, so the images contain no real scar tissue characteristics beyond what LeFusion learned.
- No seed: the generated images cannot be regenerated exactly. The backup is the only copy of this set.
- The crop uses the ground-truth label box (see the plan below).

## 2026-11-03: reference recomputed from train cases only; insert list v2
- The accept rules of `mask_diversity.evaluate()` compare each insert with a "real" reference (`synthetic_generation/mask_diversity_reference.json`). The reference used for the insert run was computed from every `Case_P*` folder (67 cases), so it **included the test patients**; the contiguity maximum (0.934) and the MVO-touch minimum (0.968) came partly from them.
- It is now computed from the 54 train pathological cases only (`compute_reference` reads `splits/split_v1.json`): contiguity 0.3665 to 0.8882 (was 0.3665 to 0.9343), MVO touch minimum 0.9735 over 32 cases (was 0.9683 over 40). A 72 x 72 x 10 crop does not change the score (difference 0 on all 54 train cases), so the full-size reference is valid at the insert resolution.
- Re-applying the reference-dependent rules to the 200 inserts (`experiments/reapply_reference.py`): 0 rejected under the old reference, 3 under the new one, all on MVO touch: Case_N030__insP02 (0.971), insP03 (0.970), insP04 (0.969), against a minimum of 0.974. Contiguity passes for all 200.
- `experiments/insert_list_v2.txt` marks those 3 as excluded and the other 197 as included. No file was deleted. The segmentation comparison uses the 197.
- The old reference file is kept in a local file outside the repo (pass it with `--old`) (it is also in git history).
- The other accept rules (area ratio, lesion leaving the wall, lesion lost) do not use the reference and were not repeated.

## 2026-11-03: rule-based report baseline and the circularity of its location score
- Baseline: `experiments/rule_based_report.py`, a fixed template filled from the expert mask of the slice shown to Gemini, 80 train + 20 test cases, no AI, no training.
- **Its score on the existing location check is circular.** The wall location is computed by `assign_segment()`, the function the check compares against, so the match is 66 of 66 by construction. It is a ceiling for that check, not accuracy.
- Independent check (`experiments/location_check_independent.py`, separate code, pixel-wise share of infarct pixels inside the claimed sectors, right if >= 0.5, declared before scoring): rule-based 41 of 66 right (62%, mean share 0.63); Gemini 20 of 39 (51%, mean 0.54). On the 39 cases where Gemini names a wall: rule-based 26 of 39 (mean share 0.67), Gemini 20 of 39 (0.54). The rule-based text uses the arc-midpoint segment, which misses much of a wide lesion.
- Other existing checks (format, negative statements, presence on the slice) are 100% for both and do not separate them. Gemini names a checkable wall in only 39 of 100 reports.
- Caveats: the sector orientation (image top = anterior, right = septal) is assumed in both checks; ring level is not checked; test cases use the older 100-report folder.

## 2026-11-03: two-sided location check, shuffle baseline, rule-based v2, new Gemini reports
Scores are in `~/backups/full_insert_v1/reports/location_scores_v2.csv` (`experiments/score_reports.py`). Denominators are "right / checkable"; a report is checkable only if it names a wall in the [region: infarct] sentence AND the slice shown has infarct pixels.

Checks (thresholds declared before scoring, none tuned):
- **existing**: wall words vs the arc-midpoint AHA segment (`check_location_claims_batch` logic).
- **recall-only** (independent, `location_check_independent.py`): share of infarct pixels in the claimed sectors (lenient word map) >= 0.5.
- **two-sided** (independent, from `docs/claim_geometry_score_design.md`): strict word map; right only if EVERY claimed sector holds >= 10% of the infarct pixels AND the claimed sectors together hold >= 80%.
- **shuffle**: each report paired with another case's mask slice, 1000 seeded permutations without fixed points; chance = mean of right / checkable, 5th to 95th percentile in brackets.

| source (100 cases) | existing | recall-only | two-sided |
|---|---|---|---|
| rule-based v1 | 66/66 = 1.00 (chance .27) | 41/66 = .62 (.26) | 4/66 = .06 (.02) |
| rule-based v2 (sectors >= 15%) | 9/66 = .14 (.05) | 66/66 = 1.00 (.55) | 65/66 = .98 (.09) |
| Gemini old100 (September folder) | 25/50 = .50 (.29) | 28/50 = .56 (.33) | 9/50 = .18 (.07) |
| Gemini new100 (pinned config, 2 Nov) | 24/37 = .65 (.33) | 21/37 = .57 (.30) | 8/37 = .22 (.07) |

- The 20 test cases separately (right / checkable; chance in brackets), existing | recall-only | two-sided: rule-based v1 13/13 | 9/13 | 3/13; rule-based v2 4/13 | 13/13 | 13/13; Gemini old 5/10 | 7/10 | 2/10; Gemini new 7/8 | 7/8 | 4/8. Chance levels on 20 cases are wide (for example 0 to 0.67); these are small counts, not evidence of a difference.
- Rule-based v1 on the existing check (66/66) is circular. Rule-based v2 on the independent checks is also close to a ceiling: v2 names the sectors from the same pixel shares the independent check uses, so 65/66 is not independent evidence. v2 on the existing check (9/66) shows a defect of that check: it requires every named word to sit inside the single arc-midpoint segment, so a complete multi-sector description scores wrong.
- Gemini beats shuffled chance on every check (for example two-sided .22 vs .07), but the two-sided score is low: most Gemini location claims name one wall for a lesion that spans several sectors. Wilson 95% intervals are wide (24/37: .49 to .78; 25/50: .37 to .63), so new vs old is not a demonstrated difference; the new folder has fewer checkable reports (37 vs 50).
- Other existing checks (format, negative statements, presence) are 100% or near it for all four sources and do not separate them.
- **Non-determinism**: with the same pinned settings (vertex, gemini-3.1-flash-lite, temperature 0, seed 42), 71 of the 80 train reports of the new run are identical to the 80-case run (`run_train_v1`); 9 differ. The old September folder matches the new one on 0 of the 20 test cases (earlier settings, no record of them).
- New reports: `EMIDEC/run_all100_pinned/outputs_region_grounded/` (100 records, each with `generation_settings`: vertex, gemini-3.1-flash-lite, 0.0, 42; none off-config). Old folders untouched. Script: `experiments/run_all100_pinned.py`.

## 2026-11-03: nnU-Net 2D trial, arm 1 (one run, 20 epochs, L4)
- Setup: Dataset501_EMIDECArm1 (80 train volumes, 72 x 72 x 10, [-1, 1], no normalization by nnU-Net), nnU-Net 2.8.1, torch 2.15.0, trainer `nnUNetTrainer_20epochs`, fold `all` (no validation split), L4 GPU, 8 CPUs. No test case, no insert.
- Epoch time: first epoch 98.0 s (warm-up), then 8.60 s on average (8.25 to 9.51 s) over the next 19. The 20 epochs took 261.5 s; the training command took 360.3 s in all (about 99 s fixed: start-up, planning, final pass over the 80 training volumes). Preprocessing took 19.1 s on CPU. Wall time of the GPU step as seen from here was about 19 minutes, mostly waiting and container start, which I could not separate.
- Extrapolation (98 s first epoch + 8.60 s per further epoch + 99 s fixed): 250 epochs about 2,340 s (39 min); 1000 epochs about 8,790 s (2.4 h). At about $0.80/h for an L4 (rate from memory, not checked) that is about $0.5 and $2.0 per run; 9 runs (arms 1 to 3, 3 seeds) about $4.7 at 250 epochs and $17.6 at 1000. Arms 2 to 5 may be slightly slower with the custom insert-mixing trainer, which is not built yet. Exact cost: Modal billing page.
- The "validation" Dice from `-f all` is on the TRAINING cases (mean foreground Dice 0.819; LV 0.964, myocardium 0.891, infarct 0.643, MVO 0.778 after 20 epochs). It only shows that the pipeline learns; it is not a performance number and no test case was used.
- A first launch failed at container start (config.py was not shipped into the image); fixed with `add_local_file`; no compute was billed for the failed start. Two launch chains briefly ran at once; both were stopped before any container ran, and one chain produced the single reported run.

## 2026-11-03: declarations (before any arm run)
- 1000 epochs for every arm (decided from the trial: 8.6 s/epoch, about 2.4 h and about $2 per run on an L4; not revisited after results).
- Report-side location scoring: two-sided check primary, recall-only secondary, the existing check a legacy column. Its defect is documented in README.md: it requires every wall word to fall inside the single arc-midpoint segment, so complete multi-sector descriptions score wrong (rule-based v2 9/66 vs 65/66 two-sided).
- Plan: `experiments/SEGMENTATION_COMPARISON_PLAN.md` (declarations section).

## 2026-11-04: launch record, arms 1-3 x seeds 0,1,2 (1000 epochs, one L4 job each)
Authorised by the user ("Go for the 9 runs"). Recorded BEFORE launch.
- Code: branch `launch-arms-1-3`, launcher commit `cbb81ecf87815bfe5a25567bef29b5147fb760a1` (parent `926eacf`, tip of the PR stack #11-#29).
- Software on Modal: nnunetv2 2.8.1 (pip pin), torch resolved by pip at image build (local venv: torch 2.15.0; the Modal container's torch version is printed in each job log and is recorded below when read), python 3.11, L4, 8 CPU, 16 GB.
- Datasets (sha256 of the sorted per-file sha256 list, first 16 hex; uploaded to volume `cardiac-data` under `nnunet/nnUNet_preprocessed/`): Dataset501 raw 3c2ba7f5ef0c8a42 (161 files), preprocessed a5981e11a416f50c (323 files); Dataset502 raw 561365462b21d2d1 (555 files), preprocessed b608c36bbd4a928e (1111 files). Preprocessed 501 on the volume was replaced by the local copy.
- Seeds: 0, 1, 2 (env EMIDEC_SEED), same in every arm.
- Jobs and exact command per job (`nnUNetv2_train <dataset> 2d all -tr <trainer> -device cuda --c`, env EMIDEC_SEED, EMIDEC_SYN_FRACTION, nnUNet_results=/cardiac-data/nnunet/results/arm{A}_seed{S}):
  arm 1: 501, nnUNetTrainerEmidec, syn 0; arm 2: 502, nnUNetTrainerEmidec, syn 0.3333; arm 3: 501, nnUNetTrainerEmidecStrongAug, syn 0; each for seeds 0, 1, 2.
- Launcher: `modal run --detach experiments/nnunet/modal_nnunet.py::run_arms --arms 1,2,3 --seeds 0,1,2` (spawns 9 calls). Changes vs PR #28: spawn instead of starmap, `--c` added, volume commit every 120 s so logs are readable, job raises on non-zero exit or missing checkpoint_final.pth (retries=1).

## 2026-11-04: health check of the 9 running jobs (read at about 11:27 CET, about 2 h after launch; the 10-15 min check was late)
- All 9 containers ran in parallel (no queueing). No Traceback, no NaN in any log. Epochs done at the read: arm 1 seeds 0/1/2: 747/768/740; arm 2: 688/670/522; arm 3: 499/489/467 (of 1000).
- Median epoch time: arm 1 7.35-7.87 s, arm 2 7.44-7.76 s, arm 3 7.63-8.04 s (first epoch 73-98 s). Train loss first epoch 0.20-0.35, latest -0.72 to -0.86 (falling). Training-case pseudo Dice (last epoch, first three classes): arm 1 0.99/0.96/0.93, arm 2 0.98/0.94/0.91, arm 3 0.97/0.91/0.85 (training data, not performance).
- Arm 2 log line: "synthetic fraction 0.3333 (n per batch 8 of 24)". The per-batch insert count is not logged on Modal; the exact 8 of 24 was verified in the local test only.
- Modal container torch version not found in the logs; not recorded.

## 2026-11-05: finish record, arms 1-3 x seeds 0,1,2
Launched from commit `a76a706` (branch `launch-arms-1-3`), 2026-11-04 about 09:22 CET. Checked 2026-11-05 13:10 CET.
- All 9 jobs have `checkpoint_final.pth` on the volume (`nnunet/results/arm{A}_seed{S}/.../fold_all/`) and exactly one `training_log_*.txt` each, with 1000 epoch-time lines, no Traceback, no NaN: **all 9 ran uninterrupted, none retried or resumed** (a resumed run would have a second log file).
- Per job (epochs, final train loss, summed epoch time s, first-to-last log timestamp s, last "Mean Validation Dice" which is on TRAINING cases with `-f all`, not performance):
  arm 1: s0 1000, -0.892, 8362, 9508, 0.981; s1 1000, -0.890, 7968, 9568, 0.982; s2 1000, -0.891, 7808, 9398, 0.981.
  arm 2: s0 1000, -0.862, 7732, 8908, 0.970; s1 1000, -0.861, 7954, 9116, 0.970; s2 1000, -0.862, 7726, 9365, 0.970.
  arm 3: s0 1000, -0.792, 8390, 10023, 0.950; s1 1000, -0.790, 8154, 9763, 0.951; s2 1000, -0.792, 7762, 8882, 0.949.
- Total epoch time over the 9 jobs: 71,856 s (20.0 GPU-hours of epochs); per job 2.1-2.3 h of epochs, 2.5-2.8 h first-to-last log line. The Modal bill was not read; cost unverified.
- The Modal container torch version is not printed in any training log; not recorded. nnU-Net 2.8.1 is pinned in the image.
- No test case was used.

## 2026-11-09: evaluation script finalised and declarations (no test case used)
- `experiments/nnunet/evaluate.py` now: paired patient-level bootstrap (10,000 resamples, RandomState(0)) for 2 vs 1 (PRIMARY), 3 vs 1 and 2 vs 3 (SECONDARY); secondary table of infarct false-positive voxels on the NORMAL cases (mean +- std over seeds, and the number of normal cases with any predicted infarct voxel); no verdict printed on train. Final SHA-256 `cf6860f9f787940c929611c8c4b83c909ff8e7989fc670200aed8c068a20e4b4`.
- Tested on 4 TRAIN pathological + 4 TRAIN normal cases for all 9 models (arm 3 included). Those numbers are training-case fit, not performance.
- Declarations: `experiments/EVAL_DECLARATIONS.md`. Next: wait for the explicit "run on test".

## 2026-11-09: MedGemma-4B zero-shot, 3-case check (the other 97 cases not run)
- Script `experiments/medgemma_100.py`: Gemini's exact system and user text (`gemini_region_grounded_report`, unchanged) and the same plain + overlay image pair (middle slice), MedGemma's chat template. google/medgemma-4b-it revision `290cda5eeccbee130f987c4ad74a59ae6f196408`, bf16, greedy (do_sample False), max_new_tokens 1024, A10G, torch 2.15.0+cu132, transformers 5.22.2. Output folder `run_medgemma_100/outputs_region_grounded/` under the EMIDEC root (new; 3 records).
- Cases Case_N006 (normal), Case_P001, Case_P002. N006 degenerated into a repeating list (59+ items, hit the 1024-token limit, 42 s); P001 and P002 gave 103 and 107 tokens, short generic text with all four regions present, one tag outside Findings. Container time 98.6 s (a first attempt of the same call failed on result deserialization after running; it was billed too). Estimated cost for the check about $0.03 x 2 at an unverified $1.10/h.
- Hard cap 3 USD (time cap in the script). Waiting for the user's decision on the other 97.

## 2026-11-09: test evaluation of the 9 nnU-Net models (run once, both crops)
- Run 2026-11-09 (02:09-02:21); entry written 2026-12-08.
- Authorised by the user ("run on test"). Run 02:09 to 02:21 CET by `~/nnunet_work/run_test_all.sh`: `evaluate.py dice --split test --confirm "run on test"` for crops labelbox and centre, arms 1,2,3 x seeds 0,1,2 (18 calls, all exit 0). Script SHA-256 `cf6860f9f787940c929611c8c4b83c909ff8e7989fc670200aed8c068a20e4b4` (checked again before this entry; printed in every run header). Script not edited. Final checkpoints only (`checkpoint_final.pth`). 20 test cases, 13 pathological, 7 normal. CPU prediction, no crash, no rerun.
- This entry was written after the fact: the run and the summary files existed before they were logged here. `summary` was rerun for both crops and is byte-identical to the saved files.
- Outputs: `experiments/results/test_summary_labelbox.txt`, `test_summary_centre.txt` (summary text), `experiments/results/segmentation_test_csv/dice_test_*.csv` (18 per-case CSVs; CSVs are normally git-ignored and were added with `git add -f`).
- Headline (infarct Dice, 13 pathological cases, 10,000-resample patient bootstrap): labelbox crop, PRIMARY 2 vs 1 +0.0376 [+0.0165, +0.0607] (excludes 0); 3 vs 1 +0.0036 [-0.0102, +0.0173]; 2 vs 3 +0.0339 [+0.0149, +0.0572]. Centre crop: 2 vs 1 +0.0242 [+0.0034, +0.0454]; 3 vs 1 -0.0046 [-0.0265, +0.0223]; 2 vs 3 +0.0287 [+0.0121, +0.0461]. Full tables in the summary files.
- False-positive infarct voxels per normal case (mean over seeds): labelbox arm 1 4.67, arm 2 33.90, arm 3 9.43; centre arm 1 28.38, arm 2 34.19, arm 3 8.24. Arm 2 has more than arm 1 in the labelbox crop.
- CSV SHA-256 (also in `experiments/results/segmentation_test_csv_SHA256.txt`):
```
ea6e665a1a04d746c435239ac68dc4a4f42ab56cc67d2d938e3ce9cf2ca6b6eb  dice_test_centre_arm1_seed0.csv
2885e94b45c980186b107c76871b6a58755c65dbcacfda3e675b5bbab37712ee  dice_test_centre_arm1_seed1.csv
a9dab9bb7846cce379e33cd43d26ec345223e18ed53bf80281f86996cd41d4f3  dice_test_centre_arm1_seed2.csv
25b656ec13f57847200073b0ba3ff3a614cb6c2102bdc74ecbc858aceb8e1b64  dice_test_centre_arm2_seed0.csv
ef2b6de75854d9b7c9be4af0621d736bfd9aaa9c764f9f3dda80b5445deea311  dice_test_centre_arm2_seed1.csv
2675cf3b1d98011dd789dca4bf574f6adb6787a9cd47dd32721757cc7ffed8f9  dice_test_centre_arm2_seed2.csv
7e666043474d2094e79eaa849721be9a4643384ed3f9942b9b865d2cdda7db81  dice_test_centre_arm3_seed0.csv
1929bb59f3ed0e9b272ddeabdaa557d46ab499fa71c26f97d003ddbf2479663c  dice_test_centre_arm3_seed1.csv
a86527739fe0244a2686df9d5ad988afc7377af0bbae4c62cf468a2e129b0956  dice_test_centre_arm3_seed2.csv
8ab1cb8020d5f9bca847e50f246fe81d32860e9d742f9e04b0cbe7d91d7ca636  dice_test_labelbox_arm1_seed0.csv
52f75940f3728d9e8494f0050fee0f571f98346e71a40bf978483f37a1316f96  dice_test_labelbox_arm1_seed1.csv
4ef4ed5235e60931d34591e86f3043c7fe2526b053d97c472597b6658553495a  dice_test_labelbox_arm1_seed2.csv
4f05e309242169eeb83b36c632c99522d64d12acf26ee312d8442a4cb2d8e89e  dice_test_labelbox_arm2_seed0.csv
22ab36a6b60092de28614a80d4c1bb3b44172209190066340379228ac9a36d59  dice_test_labelbox_arm2_seed1.csv
f20ae05c47b5f004a5b89b934dfe15ee5a0414a27f5b4575f85be3419a17d74d  dice_test_labelbox_arm2_seed2.csv
35379ba816503e78e3f5fb0fe8fd4b19c67aa50054c04cae17bbe17a74ce43ea  dice_test_labelbox_arm3_seed0.csv
4a56070c910e05aa5df3b4c1d704c17e8db4201ac0eb47cf7ba227994a0f7589  dice_test_labelbox_arm3_seed1.csv
e26c56f4b4194b6329f3f33841926bc22c61a279db31424ae753aef8629a1662  dice_test_labelbox_arm3_seed2.csv
```

## 2026-11-09: MedGemma-4B zero-shot, all 100 cases
- Dates (from the file times of the output records): the 3-case check (written 2026-11-09 01:35) and the first 50 further cases (01:35 to 02:21, earlier session) ran on 2026-11-09; the last 47 cases (24 + 23, 12:40 to 12:48) ran on 2026-12-08. Entry written 2026-12-08.
- Same script (`experiments/medgemma_100.py`, unchanged), revision `290cda5eeccbee130f987c4ad74a59ae6f196408` in all 100 records, greedy, max_new_tokens 1024, Gemini's prompt text. 3 cases from the check, 50 from an earlier session of this run (not logged at the time), and 47 now in two chunks (24 and 23 cases; container 480 s and 448 s). Records: `experiments/results/medgemma_100/`; counts: `experiments/medgemma_summary.py` -> `experiments/results/medgemma_summary.txt`.
- Hit the 1024-token limit: 25 of 100. Median 120 new tokens. Names a wall for the infarct: 7 of 100 (P026, P039, P063, P069, P096, P097, P099; regex, not read one by one beyond the printed sentences; P063 and P099 say "edema ... [region: infarct]"). Technique line with scanner/sequence detail (Tesla, SSFP, cine, gadolinium, ...): 47 of 100 (regex; the model was not given scanner information). Location correctness against the mask was NOT scored.
- Cost: the 2 chunks of this session about $0.29 and the 3-case check about $0.06 at the unverified $1.10/h; the earlier session's container time and the failed attempt (billed) were not recorded, so the total is not known; below the $3 cap by every estimate (total generation time of the 100 records is 1,493 s). Modal billing page not read.

## 2026-12-10: orientation case count (correction)
- Written 2026-12-10; it concerns the README remark of an earlier date. The number of cases inspected to fix the orientation (image top = anterior, right = septal) was never logged. The README's earlier "5 cases" was an unlogged remark and has been removed. The author will re-check the 20-case `orientation_sample.png` (made by `verification/make_orientation_sample.py`). Until then the orientation is assumed, not confirmed by a cardiologist.

## 2026-12-10: slice-order check and orientation declaration
- Hypothesis (stated by the author before the check ran; recorded here after the run, not in a file beforehand): the LV cavity is smaller at the apex, so the apex is the LOW-index end of the slice axis.
- Check: `verification/slice_order_check.py`, 80 train cases, cavity (label 1) area per labelled slice. Result: larger cavity at the high-index end (last 2 vs first 2 labelled slices) in 80, at the low-index end in 0, ties 0, fewer than 4 labelled slices 0. Spearman between slice index and cavity area: positive in 80 of 80, median +0.831. The hypothesis is supported: slice 0 = apex.
- Header check (same day): all 80 train images carry the same affine, diag(-1, -1, 1) with zero origin; the NIfTI headers are placeholders and give no orientation. Which side the RV is on (left/right) is not established; the anatomy readings of `verification/orientation_crops.png` are tentative and lean towards the opposite of the code's assumption (image right = septal).
- Declaration: location scores will be reported under both orientations (assumed, and septal/lateral mirrored; `experiments/orientation_sensitivity.py`). The primary orientation is chosen from the clinician's answer, not from the scores. Dice results do not depend on the orientation.
- Gemini location scores under both orientations (existing reports only, no new runs; assumed orientation reproduces the 2026-11-03 numbers) are in the next entry.

## 2026-12-10: Gemini location scores under both orientations
`experiments/orientation_sensitivity.py` (default and `--mirror`), recall-only and two-sided checks, shuffle baseline 1000 permutations seed 42; right / checkable (chance, 5th-95th percentile). No orientation is chosen here.
| source | check | assumed (right = septal) | mirrored (septal and lateral swapped) |
|---|---|---|---|
| gemini old100 | recall-only | 28/50 = .56 (.33 [.21-.46]) | 22/50 = .44 (.30 [.19-.42]) |
| gemini old100 | two-sided | 9/50 = .18 (.07 [.00-.14]) | 5/50 = .10 (.06 [.00-.13]) |
| gemini new100 | recall-only | 21/37 = .57 (.30 [.17-.46]) | 15/37 = .41 (.29 [.14-.42]) |
| gemini new100 | two-sided | 8/37 = .22 (.07 [.00-.14]) | 4/37 = .11 (.08 [.00-.17]) |
- The legacy check (arc-midpoint AHA segment) and the rule-based reports are not included (the rule-based reports use the same orientation to write their text, so mirroring only the scorer would be inconsistent).

## 2026-12-10: correction to the orientation entries above (wording only; the earlier text is left as written)
- (a) The anatomy readings mentioned in "slice-order check and orientation declaration" came from `orientation_sample.png` and a 6-case figure, not from `verification/orientation_crops.png`.
- (b) The apex hypothesis was stated in the project chat before the run (not in a file). The earlier line "stated by the author before the check ran; recorded here after the run, not in a file beforehand" means the same.
- (c) "lean towards the opposite of the code's assumption" is replaced by "inconclusive": the readings do not settle which side the RV is on. START_HERE, README and the `assign_aha17_segment.py` docstring now say "inconclusive".
- Prompt check (read only, nothing changed): the pinned Gemini prompt text, `report_generation/prompts_region_grounded.py`, contains no orientation hint (no septal, lateral, RV, left/right, or anterior in the text sent; the only "anteroseptal" is in the `__main__` self-test report, which is not sent). The images sent are the plain and overlay PNGs of the stored array (`Image.fromarray`, no flip, no text or arrows drawn); the overlay colours are the only additions. `include_measurements` is False by default and the runs use the default, so the measurements JSON is not sent. MedGemma got the same text and images (`experiments/medgemma_100.py`).

## 2026-12-10: lung-side check, declared before the script is written or run
- Hypothesis: on mid-ventricular slices (the middle third of the labelled slices) the outer ring of the LV on the lateral side (touching lung) is darker than on the septal side (touching RV blood), so the image side with the darker ring is lateral.
- Decision rule: if the same side (image left or image right) is darker in at least 64 of the 80 train cases, report that side as lateral (supporting evidence, not confirmation); otherwise report "uninformative".
- Declaration: the primary orientation comes from the clinician; if none is available, from this check; never from the Gemini scores.

## 2026-12-10: lung-side check, result
`verification/lung_side_check.py`, 80 train cases, mid slices, ring 4 to 12 px, sectors within 45 degrees of image-left and image-right. Left darker in 59, right darker in 21, ties 0; median left minus right -0.0472 (window units). Declared rule: the same side darker in at least 64 of 80 to report it as lateral; 59 is below 64, so the result is reported as **uninformative**. Not a confirmation or a refutation of either orientation.

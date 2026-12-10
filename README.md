Copyright (c) 2026 Amdjed Khelifi. All rights reserved. See LICENSE.

**New here? Read [docs/START_HERE.md](docs/START_HERE.md) first (10 minutes: what exists, results, limits).**

# Cardiac MRI Grounded VLM

Research code for cardiac MRI reports that can be checked against the scan: region-grounded report generation, synthetic data, geometry checks, and physician review. For a plain-language summary of the whole project, see [PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md).

## Repo structure

```
data_pipeline/         EMIDEC loading, measurement extraction, overlay rendering
report_generation/     Prompt scaffolds + runners for Gemini/MedGemma report generation
verification/          Quantitative geometry checks (angular coverage, contiguity, AHA17)
synthetic_generation/  LeFusion synthetic MRI+mask generation on Modal
physician_tool/        Flask web app for physician review (Module 1: image/mask, Module 2: reports) + Modal deployment
docs/                  Additional project context
```

### `data_pipeline/`
- `measurements.py` — extracts infarct volume, infarct %, MVO volume, affected slices from a mask
- `patient_schema.py` — parses EMIDEC clinical `.txt` files (note: must be read as `cp1252`, not UTF-8 — EMIDEC uses non-breaking spaces before colons, a French typographic convention, which silently breaks UTF-8 parsing)
- `overlay_renderer.py` — renders MRI + mask overlay PNGs (red=infarct, yellow=MVO)
- `scan_all_cases.py` — scans all 100 EMIDEC cases, builds a summary CSV
- `build_patient_jsons.py` — builds per-patient JSON records with measurements + clinical metadata
- `verify_labels.py` — confirms the EMIDEC label mapping against the official challenge repo
- `overlay_renderer_synthetic.py` — same overlay PNGs for synthetic (LeFusion) cases; applies the mask axis fix and per-slice intensity normalization
- `debug_sex_field.py` — diagnostic script for the clinical file encoding issue

**Verified EMIDEC label mapping:** `0=background, 1=LV cavity, 2=myocardium, 3=infarct, 4=MVO/no-reflow`

### `report_generation/`
Two generations of approach here, both present for reference:
- `prompts.py` — **superseded.** Original approach, grounding tags pointed to measurement field names (e.g. `infarct_volume_ml`), not visual regions. The supervisor clarified this isn't real grounding.
- `prompts_region_grounded.py` — **current approach.** Tags in `[region: name]` format tied to actual segmentation regions. Verified against real geometry, not just format.
- `prompts_region_grounded_fewshot.py` / `_fewshot2.py` — experiments testing whether MedGemma's poor performance was a prompting issue (a supervisor's hypothesis). One example fixed formatting but caused content-copying; two examples made it worse. Conclusion: prompting fixes format, not reliable content understanding, at 4B scale.
- `run_region_grounded_synthetic.py` — region-grounded Gemini reports for synthetic cases (no clinical data, image + overlay only)
- `run_*.py` — runners for each experiment (Gemini and MedGemma, original and region-grounded, fewshot variants)
- `modal_medgemma.py` — Modal deployment for MedGemma-4B-IT (A10G GPU)
- `compare_baselines.py`, `recheck_region_grounding.py`, `recheck_any_folder.py` — automated checkers for grounding format compliance. **Note:** the checker logic went through several real bug fixes (markdown formatting artifacts, then numbered-list formatting artifacts breaking the sentence-counting heuristic) — see `recheck_any_folder.py` for the current, most robust version.

### `verification/`
Quantitative tools to check report claims against actual mask geometry, rather than trusting model output or eyeballing images.
- `verify_slice_claims.py` — `angular_coverage()` (what % of the ring a region covers), `contiguity_score()` (smooth solid arc vs. scattered fragments), `position_along_arc()` (is a region centered or off to one edge)
- `assign_aha17_segment.py` — computes AHA 17-segment assignment from mask geometry. **Orientation:** image top = anterior, image right = septal, slice 0 = apex and last slice = base (see the orientation status in the docstring of that file and in `docs/START_HERE.md`: headers are placeholders; slice order supported; left/right not confirmed; anatomy readings inconclusive). Limitation: base/mid/apical is a coarse thirds split of the slice stack on 5-9 slices (4-10 across EMIDEC), not a precise measurement.
- `check_location_claims_batch.py` — checks the wall named in every report (anterior/inferior/septal/lateral) against the AHA17 wall computed from the mask
- `spot_check_reports.py` — checks reports for P019, P004, P055, P060 against geometry already established
- `slice_consistency_metrics.py`, `scan_real_consistency.py` — slice-to-slice smoothness of cavity size/centroid on real cases (shared metric used by the synthetic checks)
- `render_case_bullseye.py` — renders a real, data-driven AHA17 bullseye plot colored by actual computed infarct/MVO involvement per segment

This tooling has already caught real issues worth knowing about: a report claiming MVO was "central" when it was actually near one edge (0.81 on a 0=edge/0.5=center/1=edge scale), and a claimed "anteroseptal" location that was actually "mid anterior."

### `synthetic_generation/`
LeFusion (`github.com/HINTLab/LeFusion`) deployed on Modal to generate synthetic EMIDEC-style cardiac MRI + masks from pretrained weights.
- `modal_lefusion.py` — the Modal app. Functions: `setup_data_and_weights`, `generate_synthetic_emidec` (A100; `max_cases` for small batches; `reuse_when_exhausted=True` reuses real cases under unique `__dup` filenames once the unused pool runs out), `analyze_synthetic_geometry`, `scan_all_slices_geometry`, `compare_synthetic_to_real_mask`, `render_synthetic_case`
- Generation notes: the staging folder is now emptied every run (before, old cases were silently reprocessed), and LeFusion's hardcoded 10-case test split is excluded from the input pool (about 47 usable cases). Local output is now 103 synthetic cases.
- `check_synthetic_consistency.py`, `plot_consistency_comparison.py` — slice-to-slice smoothness for synthetic cases, and real-vs-synthetic plots. Full details: [synthetic_generation/README.md](synthetic_generation/README.md)
- `trigger_lefusion.py` — triggers generation on the **deployed** app (not `modal run`, see note below)
- `check_lefusion_result.py` — polls a spawned job by call ID, works from any session
- `render_and_download.py`, `check_synthetic_geometry.py`, `check_all_slices.py` — inspection/visualization tools for synthetic cases
- `scan_real_case_all_slices.py`, `compare_two_real_cases.py` — matching tools for real cases, used to build fair real-vs-synthetic comparisons
- `check_real_vs_synthetic_identity.py` — checks whether a "synthetic" case is genuinely new content or effectively a copy of its real conditioning case (axis-order-corrected, resolution-resampled pixel comparison)

**Important workflow note:** use `modal deploy modal_lefusion.py` then `python trigger_lefusion.py`, never `modal run`. `modal run` creates a temporary app that gets torn down the moment the local script finishes, which silently kills any spawned background job — confirmed via a real run that showed `Status=Cancelled` with zero containers ever going live.

**Known real bugs already fixed in this pipeline** (worth knowing before assuming something new is broken): pip version conflicts with LeFusion's pinned dependencies, two packages missing from a hand-transcribed requirements list (fixed by installing LeFusion's complete original list instead), a conflict where LeFusion's pinned `typing_extensions` broke Modal's own SDK, a missing system graphics library for `opencv-python`, a nested-path issue in the preprocessed data archive, and — most subtly — the synthetic mask array is stored with a different axis order than the image array (`[D,H,W]` vs `[H,W,D]`), which is corrected in every function that touches mask data.

### `physician_tool/`
Flask web app for physician review, with two modules. Decisions are appended to JSONL files in `annotations/`.

- **Module 1, image/mask validation.** Real and synthetic cases in one list. Scroll slices, toggle the mask, optionally draw a box, accept or reject, add a comment. Reopening a case pre-fills the earlier decision. `Export accepted dataset` gives a JSON list of accepted cases. Keys: `A` accept, `R` reject, arrows to move, `Enter` to submit. Saves to `annotations/image_validation.jsonl`.
- **Module 2, report validation.** Shows a generated report next to its slice. Physicians can flag individual sentences, or use the callout view: one card per finding in a row above the image, each tied to a region computed from the mask, with editable text. Works for real and synthetic cases. Saves to `annotations/report_validation.jsonl`. Export (`/api/export_reports`) includes flagged sentences from rejected reports too, for error analysis.
- `modal_physician_tool.py` — deploys the app on Modal with basic auth: `modal deploy physician_tool/modal_physician_tool.py`. Needs volume `physician-tool-data` (`real_cases/`, `synthetic_cases/`, `outputs_region_grounded/`, `overlays/`) and secret `physician-tool-auth` (`BASIC_AUTH_USER`, `BASIC_AUTH_PASSWORD`). If the live app shows zero cases, run `modal run physician_tool/modal_physician_tool.py` to list the volume contents.

Run locally:
```bash
pip install flask nibabel numpy matplotlib scipy
export REAL_CASES_DIR=/path/to/emidec/cases
export SYNTHETIC_CASES_DIR=/path/to/downloaded/synthetic/cases
export REPORTS_DIR=/path/to/outputs_region_grounded       # Module 2
export REPORT_OVERLAYS_DIR=/path/to/overlays              # Module 2
python physician_tool/physician_tool.py
```
Then open `http://localhost:5050`.

Synthetic cases must be downloaded first, since they live on the Modal volume:
```bash
modal volume get cardiac-data LeFusion_output/Image ./synthetic_cases/Image
modal volume get cardiac-data LeFusion_output/Mask ./synthetic_cases/Mask
```

## Synthetic data limitations

Applies to the LeFusion insert run v1 (200 volumes, `experiments/EXPERIMENT_LOG.md`) and to the earlier synthetic cases.

- **LeFusion keeps the input mask.** It only paints texture inside the infarct / MVO regions of the mask it is given; labels 1 and 2 pass through and the output mask equals the (padded) input mask. New lesion shapes therefore come only from our own mask edits (`synthetic_generation/mask_diversity.py`, `build_staged_test.py`), never from the generator.
- **Pathological hearts are not augmented.** LeFusion regenerates only labels 3 and 4, so an old scar that the edited mask now calls healthy would stay bright in the image (image and mask would disagree). The inserts put real lesion masks into NORMAL train hearts only, which have no old scar.
- **Contrast is about 63% of real.** Lesion minus healthy wall on the [-1, 1] scale: inserts +0.146 vs real train +0.231; infarct voxels only +0.149 vs +0.247. 157 of the 200 are inside the real range, 43 are fainter than the weakest real lesion (0.099). MVO contrast is close to real (+0.121 vs +0.106).
- **Little source variety.** 25 normal hearts x 8 lesions; 43 of the 54 library lesions were used (each 1 to 9 times); Case_N016 could take none.
- **No seed.** LeFusion's inference has no seed option, so the generated images cannot be regenerated exactly (the masks can). The backup of the run is the only copy.
- **Test leakage risk in the weights.** The inputs contain no test patient (checked), but LeFusion's pretrained weights probably saw the test patients, because they were trained on EMIDEC without our split.
- **Unique shapes.** Defined exactly: trim empty end slices, unroll the wall into 5 relative slice positions x 24 angle bins, mark a cell as lesion when at least 25% of its wall pixels are lesion, call two lesions the same shape when the footprint IoU is at least 0.6 after the best circular shift along the angle axis, and count with leader clustering in file order (`experiments/unique_shapes.py`). Result: 31 unique shapes among the 54 real train lesions; real + the 200 inserts 54; counting rotation as different ("shape + location") 40 real, 121 real + inserts. This is not the "about 47" that appears in the meeting notes and in the repo (README, overview): that figure is the number of usable LeFusion input cases (57 pathological minus LeFusion's 10 held-out), not a count of shapes. Any shape count taken from the meeting notes (which I have not seen) used a different definition and should not be compared with these numbers.

## Rule-based report baseline

`experiments/rule_based_report.py` writes a report from the expert mask with a fixed template (no AI) for the 80 train and 20 test cases. **Its score on the existing location check is circular**: the template's wall location comes from `assign_segment()`, the same function that check compares against, so it matches by construction (66 of 66) and says nothing about accuracy. Read the independent check instead (`experiments/location_check_independent.py`, written separately, pixel-wise sector share of the infarct on the slice shown): rule-based 41 of 66 right (62%), Gemini 20 of 39 (51%); on the same 39 cases 26 of 39 vs 20 of 39. The two sets of claims differ (Gemini names a wall in only 39 of 100 reports), and the orientation behind both checks is not yet cardiologist-confirmed.

**Location checks, and a defect in the legacy one.** Three checks exist. The two-sided check (`experiments/location_check_independent.py`) is the primary one: right only if every claimed sector holds at least 10% of the infarct pixels and the claimed sectors together hold at least 80%. The recall-only version (at least half of the infarct pixels in the claimed sectors) is secondary. The original `verification/check_location_claims_batch.py` is a legacy column: it takes the arc-midpoint AHA segment of the infarct on the slice and requires every wall word in the report to appear in that one segment name, so a correct description naming several sectors is marked wrong (rule-based v2: 9 of 66 on it, 65 of 66 on the two-sided check), and a wide lesion is summarised by a midpoint that may hold few lesion pixels. Quote it only next to the other two and a shuffled-mask chance level (`experiments/score_reports.py`).

## Status

The data, synthetic-generation and segmentation experiments have run once on the 20 test patients (9 nnU-Net models, arms 1-3, 3 seeds); results and limits are in `docs/START_HERE.md` and `experiments/EXPERIMENT_LOG.md`.
Report generation has been run with Gemini, a rule-based template and MedGemma-4B on 100 cases; location scoring is done for Gemini and the rule-based baseline, not yet for MedGemma.
Not done: arms 4 and 5, the predicted-mask report pipeline, clinician confirmation of the left/right orientation (location scores stay provisional until then; Dice does not depend on it).

## Environment setup

- Modal account, environment `main`, persistent volume `cardiac-data`
- Deployed Modal apps: `medgemma-emidec-poc`, `lefusion-emidec-poc`, `physician-tool` (extra volume `physician-tool-data`, secret `physician-tool-auth`)
- Gemini API: if using an institutional Google account, you may hit an org policy blocking plain API keys (`API_KEY_SERVICE_BLOCKED` or requiring service-account binding) — using a personal Gmail account via [aistudio.google.com/apikey](https://aistudio.google.com/apikey) avoids this entirely
- EMIDEC dataset expected in the same folder structure as the official release: `Case_XXXX/Images/Case_XXXX.nii.gz` and `Case_XXXX/Contours/Case_XXXX.nii.gz`, plus clinical `.txt` files at the root

## Working principles established on this project

- **Verify before trusting.** Every script here was tested against synthetic data with a known correct answer before being run on real data. This caught real bugs (wrong label mapping, wrong slice auto-picking, an axis-order bug that made a rendered mask look like broken noise, a checker that mis-scored real model output due to markdown/formatting artifacts) before they wasted compute or led to wrong conclusions.
- **Don't accept results at face value.** Cross-check anything suspicious rather than smoothing it over.
- **State sample sizes and caveats honestly.** Findings from n=1 or n=3 are preliminary, not conclusive, however clean they look.

# Handoff: SIITec Hackathon 2569 round 1 (OWLv2 defect detection)

Read this first in a new session. Everything you need is in this repo (branch `claude/pensive-meitner-0gkq09`).

## The task
- Competition: SIITec Hackathon 2569, online qualifier. Organizer repo (public): https://github.com/SIITec-Hackathon-2026/round1 (`README.md`, `slides_round1.pdf`, `siitec_owl.py` = model + scoring, `siitec_ui.py` = Colab UI).
- Find defects in MVTec AD images (bottle / hazelnut / metal_nut, 11 classes) with **OWLv2 text prompts** (`prompts.txt`) + a Python `my_filter(image, detections)` (`script.py`). Score = mean F1 over 11 classes, box hit at IoU ≥ 0.3 with the same label.
- **Rules:** only OWLv2 + Python/NumPy/OpenCV. No training, no other detection model. AI assistants are allowed but must be disclosed in the video and the form.
- **Deliverables, due Fri 4 Dec 2569, 18:00:** the `.json` from the Colab **บันทึก** button, named `siitec_round1_<teamcode>_<team>.json`; a video ≤ 3 min that shows the train score in Colab.
- Judging (inferred from the slides): creativity 30%, reasoned experiments 30%, analysis 25%, presentation 15%. Round 1 is **not ranked by score**. The hidden test set is used in the final and is **rotated/flipped**.

## Current state
| Version | Files | Train score | Rotated-train score |
|---|---|---|---|
| baseline | — | 0.123 | — |
| v1 | `round1/prompts.txt`, `round1/script.py`, `round1/siitec_round1_draft.json` | 0.651 | 0.565 |
| **v2 (latest)** | `round1/v2/prompts.txt`, `round1/v2/script.py`, `round1/v2/siitec_round1_v2.json` | **0.7128** | 0.636 |

- Experiment logs (Thai): `round1/EXPERIMENTS.md` (steps 0–9) and `round1/v2/EXPERIMENTS_v2.md` (steps 10–18, threshold sensitivity).
- `round1/sweep_cell.py`: a Colab cell that sweeps thresholds and prompts using the live `app` object.
- `round1/experiments/` and `round1/v2/experiments/`: local experiment scripts. Paths are hard-coded to `/home/user/work`; adjust them.

## Key findings (do not re-derive)
- No training picture has two defect types, and 35% of pictures are defect-free.
- `find()` already restricts classes to the picture's `category`.
- Forcing "one class per picture" **hurt** (0.587 → 0.492). v2 instead uses `YIELD_TO`: weak classes give way only to confident ones.
- Short visual prompts beat "X on a Y" prompts (e.g. `a cut mark` 0.84 vs `cut on a hazelnut` 0.10). Combining several prompts or adding `-` negatives did not help. Note that negatives apply to every class of the same part.
- **metal_nut_flip:** OWLv2 scores 0. An OpenCV surface-texture measure (high-frequency energy inside the nut after resizing the nut to 600 px) separates flipped from normal perfectly → F1 1.00. It holds under rotation, mirroring and 0.6–1.5× scaling.
- **hazelnut_print:** OpenCV white-pixel detection on the shell → F1 1.00, better than OWLv2.
- Position rules use radial distance from the image centre, which is rotation-invariant. For example, bent tabs lie at radius 0.18–0.5 and small bottle chips at 0.12–0.45.
- The hazelnut on-object mask must be **filled** (holes are dark), and v2 uses a border-colour mask instead of Otsu.
- **Weak spots:** OWLv2 thresholds are fragile (±25% → F1 drops 0.1–0.2). Under rotation, cut falls 0.84 → 0.53 and crack 0.50 → 0.29. Still weakest: scratch ~0.50, crack ~0.50, bent 0.55, broken_small 0.56.
- v2 caches its OpenCV results across Colab Runs (in the `cv2` module, keyed on image fingerprint + helper code). The output is identical; Runs are ~8× faster after the first.

## Set up a local harness (CPU is fine)
```bash
git clone https://github.com/SIITec-Hackathon-2026/round1 ext/round1        # organizer code
python -m venv venv && venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
venv/bin/pip install transformers pillow opencv-python-headless numpy ipywidgets IPython
```
- Then run `round1/experiments/embed.py` (after fixing its paths). It downloads `train.zip` from the organizer releases and caches OWLv2 picture features (`cache.pt`, about 1.3 GB, **not in git**). This takes ~11 min on 4 CPU cores and ~1 min on a GPU.
- After that, every prompt or threshold experiment takes 1–5 s through `harness.py` (`candidates()`, `run_filter()`, `score()`).
- Reproduce v2: `exp_full.py round1/v2/prompts.txt round1/v2/script.py` should print `SCORE 0.7128`.

## Suggested next steps
1. Make the OWLv2-threshold classes more robust under rotation. For example, pick thresholds on the **union** of upright and rotated embeddings (re-create the rotated cache: rotate 90/180/270 + mirror, then embed again).
2. Improve scratch, crack and bent with principled cues only. Avoid single-point threshold optima; prefer plateaus.
3. Help prepare the 3-minute video script (Thai) from the experiment logs. Strongest story points:
   - flip via texture (0 → 1.00)
   - print via OpenCV
   - the failed "one class per picture" idea
   - the dark-hole mask bug and its fix
   - the rotation robustness test
4. Keep the v1/v2 files unchanged. Put new work in `round1/v3/`, log it, commit and push to this branch.

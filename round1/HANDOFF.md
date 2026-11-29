# Handoff: SIITec Hackathon 2569 round 1 (OWLv2 defect detection)

Read this first in a new session (for example a local session on the team's computer). Everything is in this repo,
branch `claude/pensive-meitner-0gkq09` (PR #10 open into `main`). The user writes in Thai; answer in Thai.

## The task
- Competition: SIITec Hackathon 2569, online qualifier. Organizer repo (public): https://github.com/SIITec-Hackathon-2026/round1
  (`siitec_owl.py` = model + scoring, `siitec_ui.py` = Colab UI, `round1.ipynb`).
- Find defects in MVTec AD pictures (bottle / hazelnut / metal_nut, 11 classes) with OWLv2 text prompts (`prompts.txt`) +
  a Python `my_filter(image, detections)` (`script.py`). Score = mean F1 over 11 classes, hit at IoU ≥ 0.3 with the same label.
- Rules: only OWLv2 + Python/NumPy/OpenCV, no training, no other detection model. AI help must be disclosed.
- Deliverables, due Fri 4 Dec 2569, 18:00: the `.json` from Colab's บันทึก button + a video ≤ 3 min showing the train score.
  The hidden test set (finals 12–13 Dec) is rotated/flipped.

## Version to submit: DINO-VI (`round1/dino_vi/`)
`script.py`, `prompts.txt`, `siitec_round1_dino_vi.json` (open it with the Colab เปิด button)

| | train (CPU fp32) | rotated/mirrored | 2-fold CV | Colab T4 (fp16) |
|---|---|---|---|---|
| v7 | 0.8711 | 0.8071 | 0.7537 | ≈ 0.853 (simulated) |
| **DINO-VI** | **0.8737** | **0.8430** | **0.7716** | **0.857** (user's run) |

- Code = `round1/v7_clean/script.py` structure (settings at the top, `_rule_*` steps, cache keyed on code fingerprint)
  + three rotation-independent rules: large crack boxes need exposed dark flesh (`CRACK_DARK`), colour/scratch boxes need
  some asymmetry (`ANOM_MIN`), bent yields to colour (`YIELD_TO`). See `dino_vi/NOTE.md`, `ALL_DATA.md` sections 15–16.
- `round1/dino_vi_explain/`: same boxes + `my_draw` writes the values each decision used on wrongly checked pictures;
  `colab_export_cell.py` exports them from Colab. Debug only (`EXPLAIN = False` to switch off).
- Walkthrough web page of DINO-VI: `docs/` (GitHub Pages) built from `round1/v7/explain/` (folder name is historical).

## Already tried, do not repeat (numbers in `round1/ALL_DATA.md`)
- Colab GPU runs OWLv2 in float16 → scores shift ~1.6%; every version drops ~0.01. Threshold search under float16 + ±3%
  jitter found nothing better (`data/fp16/NOTE.md`).
- Learned logistic-regression box scorer on explain values: train 0.886 but leak-free CV lower at every λ (`data/learned/NOTE.md`).
- New prompts: 95 sets, each with its own re-tuned threshold, on 4 sets + jitter: current prompts best for all 9 OWLv2 classes
  (`data/prompts/NOTE.md`, `table.md`).
- 25 of the 38 errors left on the rotated set also happen upright (answer-box style: holes drawn with the crack around them,
  small bottle chips drawn as the whole bottle). Going past ~0.87 needs per-picture answers = cheating; we do not do that.

## Working agreements
- A new version = a new folder (`round1/<name>/`); never edit old version folders.
- Accept a change only when no set drops (train, rotated, float16) and 2-fold CV does not drop; choose the middle of a plateau.
- Commit and push only to `claude/pensive-meitner-0gkq09`. The repo is public with an all-rights-reserved LICENSE.

## Local harness
Scripts in `round1/tools/` read two environment variables:
`SIITEC_WORK` (folder with picture sets + caches) and `SIITEC_ORG` (organizer `round1/` folder with `siitec_owl.py`).
```bash
git clone https://github.com/SIITec-Hackathon-2026/round1 ../siitec-org
python -m venv venv && venv/bin/pip install torch torchvision transformers pillow opencv-python-headless numpy ipywidgets IPython
export SIITEC_ORG=$PWD/../siitec-org  SIITEC_WORK=$PWD/../work  PYTHONPATH=$PWD/round1/tools
mkdir -p $SIITEC_WORK && cd $SIITEC_WORK
python -c "import sys; sys.path.insert(0, '$SIITEC_ORG'); import siitec_owl as so; so.get_data('train', '.')"
python $OLDPWD/round1/tools/make_rot.py siitec_round1_train siitec_round1_rot           # rotated/mirrored copy
python $OLDPWD/round1/tools/embed.py siitec_round1_train cache.pt                        # ~1.3 GB each, not in git
python $OLDPWD/round1/tools/embed.py siitec_round1_rot cache_rot.pt
python $OLDPWD/round1/tools/embed.py siitec_round1_train cache16.pt --fp16               # optional: Colab GPU numbers
python $OLDPWD/round1/tools/embed.py siitec_round1_rot cache16_rot.pt --fp16
```
- `h2.py`: train + rotated harness (`H2_FP16=1` for the float16 caches) · `cv.py`: 2-fold CV · `robust.py`: 4 sets + jitter.
- Check DINO-VI: `python round1/dino_v/experiments/measure.py round1/dino_vi` → train 0.8737 / rot 0.8430 / CV 0.7716.
- Older experiment scripts insert `/home/user/work` into `sys.path`; with `PYTHONPATH=round1/tools` they find these tools instead.

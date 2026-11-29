Build float16 OWLv2 candidate files for three prompt sets and push them to a new branch. Do not ask questions; work through to the push.

Context: a local session runs a hillclimb loop on DINO-VII (OWLv2 + OpenCV filter) on an 8 GB PC. Its gate needs float16
scores (Colab runs OWLv2 in float16) but the PC cannot hold the caches. The loop scores everything offline from candidate
JSON files named by a fingerprint of prompts.txt, so it only needs these float16 candidate files. A watcher on the PC polls
GitHub for the branch `claude/fp16-cands` and pulls the files in.

1. `git fetch origin claude/pensive-meitner-0gkq09 && git checkout claude/pensive-meitner-0gkq09` (default branch is `main`;
   everything needed is on this branch, at or after commit `c2be69d`).
2. Set up the harness as `round1/HANDOFF.md` section "Local harness" says (CPU torch is fine): clone the organizer repo
   `https://github.com/SIITec-Hackathon-2026/round1` next to the repo, `pip install torch torchvision transformers pillow
   opencv-python-headless numpy ipywidgets IPython`, set `SIITEC_ORG`, `SIITEC_WORK`, `PYTHONPATH=<repo>/round1/tools`,
   download the train set with `so.get_data('train', '.')`, make the rotated copy with
   `round1/tools/make_rot.py siitec_round1_train siitec_round1_rot`.
3. Build only the float16 caches: `python round1/tools/embed.py siitec_round1_train cache16.pt --fp16` and
   `... siitec_round1_rot cache16_rot.pt --fp16` (about 12 min each on CPU).
4. With `H2_FP16=1`, run `python round1/tools/errors.py <folder>` for each folder (paths from the repo root):
   `round1/dino_vii`, `round1/dino_vii/experiments/try/n10_nutprompt`, `round1/dino_vii/experiments/try/n11_lineprompt`.
   Each writes `$SIITEC_WORK/analysis/cands_<10 hex>_16.json` and `<name>_errors_16.json`; you should get three different
   `cands_*_16.json` files.
5. With `H2_FP16=1`, record the line printed by `python round1/tools/sweep2.py round1/dino_vi` and by
   `python round1/tools/sweep2.py round1/dino_vii` in `fp16/scores.txt`.
6. Create branch `claude/fp16-cands` from the current commit, put the three `cands_*_16.json`, the `*_errors_16.json` and
   `scores.txt` under `fp16/` at the repo root, commit, and `git push -u origin claude/fp16-cands`. Do not push to
   `claude/pensive-meitner-0gkq09` and change no other file.
Done = branch `claude/fp16-cands` exists on GitHub with those files. Reply with the file names and the two score lines.

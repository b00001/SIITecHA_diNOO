You are implementing ONE experiment for a defect-detection hackathon filter. Another process measures it; you only write code.

## Where
- Your folder: {FOLDER}. Edit ONLY {FOLDER}/script.py (and {FOLDER}/prompts.txt when the hypothesis says so) there (use edit_file / write_file). Do not touch any other file. Do not run commands.
- Read for context (read only): C:\Users\zcban\SIITecHA_diNOO\round1\HANDOFF.md, C:\Users\zcban\siitec-org\siitec_owl.py (how detections are made and scored), and the evidence files the hypothesis cites under C:\Users\zcban\SIITecHA_diNOO\round1\.
- {FOLDER}/script.py is DINO-VII v0 = DINO-VI (round1/dino_vi/script.py) with rule-1 fixes: no OpenCV boxes for flip/print (`pick_owl` picks the OWLv2 box that best overlaps the OpenCV region), no WBF, no BOX_SCALE. Line numbers in the hypothesis refer to dino_vi/script.py and may be shifted by a few lines.

## Hard rules (never break)
1. Every box my_filter returns must be an unmodified OWLv2 box from `detections` (same 4 coordinates). Keeping, dropping, relabeling, reordering, rescoring is fine; making, merging, moving or resizing a box is not.
2. Never use answers, file names, or memorized pictures; no per-picture special cases. Decisions come only from the image pixels and the detections.
3. No training/fitting, no other model. Only Python, NumPy, OpenCV.
Also: the hidden test set is rotated/flipped, so every new measurement must be rotation/flip independent.

## Code style (match the file)
- New settings go in the settings block at the top, next to related ones, with a short Thai comment like the existing ones. Every threshold you add is a top-level UPPERCASE name, so it can be overridden from outside.
- Expensive image maps go through `cached(fn, image, *params)` like the existing helpers. New decision steps are `_rule_*` functions called from `my_filter` at the right step; keep `my_filter` readable.
- Give the change a single switch so it can be turned off (for example a setting `None` or `0` = off), and make "off" behave exactly like the original code.
- Use the middle of the proposed range as the default value.
- Keep it as simple as the hypothesis allows. No prints.

## Hypothesis
{HYPOTHESIS}

## When done, answer with exactly these lines at the end (nothing after them)
OFF: <override spec that turns the change off, e.g. NEW_SETTING=None>
SWEEP: <spec> | <spec> | ...   (6 to 14 specs covering the ranges; a spec is NAME=python_literal;NAME2=python_literal)
SUMMARY: <one sentence: what you changed, which function>

# tools: harness used for every number in ALL_DATA.md

Copied from the cloud session's working folder. Paths come from environment variables:
`SIITEC_WORK` (picture sets + OWLv2 caches) and `SIITEC_ORG` (organizer `round1/` with `siitec_owl.py`). Setup steps: `../HANDOFF.md`.

| file | what |
|---|---|
| `make_rot.py` | rotated/mirrored copy of the train set (90/180/270, mirror, mirror+90, cycled) with boxes transformed |
| `embed.py` | OWLv2 picture features → cache (`--fp16` = Colab GPU) |
| `h2.py` | train + rotated harness: `load_script`, `cands`, `run`, `scores` (`H2_FP16=1` → float16 caches) |
| `cv.py` | 2-fold cross-validation (thresholds re-tuned on each half) |
| `robust.py` | 4 sets (train/rot × fp32/fp16) + 12 jittered copies each (`Bench`) |

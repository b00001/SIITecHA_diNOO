# Round 2 (on-site final, 12-13 Dec 2569)

- `organizer/` : copy of github.com/SIITec-Hackathon-2026/round2 (app, pictures, manual). Do not edit.
- `dino/`      : team work. `prompts.txt` + `script.py` = what goes in the app; `siitec_round2_DINO.json` = file for the app's "เปิด" button.
- `dino/runs/` : raw OWLv2 detections saved from friend machines (`dets_*.json`).

## Env on this PC (no OWLv2 / torch here)

`C:\Users\zcban\siitec-venv` (Python 3.13, numpy, OpenCV). Replay saved detections through `script.py`:

    C:\Users\zcban\siitec-venv\Scripts\python.exe dino\eval_local.py [dets.json] [script.py]

## OWLv2 runs on friend machines (bridge)

Env there: `C:\Users\siitec\siitec\round2-env` (team torch + transformers + OWLv2 cache) on friend1 and friend2.
Job folder = `dino/run_owl.py` + `dino/prompts.txt` + `organizer/siitec_app.py` + `organizer/siitec_io.py` + `pictures/*.jpg`, then from `C:\Users\zcban\siitec-gpu-bridge`:

    python -X utf8 bridge.py job friend1 <jobfolder> "C:\Users\siitec\siitec\round2-env\Scripts\python.exe run_owl.py" --pull out

`out/dets.json` comes back under `C:\Users\zcban\siitec-runs\friend1\<job id>\`; copy it into `dino/runs/`.

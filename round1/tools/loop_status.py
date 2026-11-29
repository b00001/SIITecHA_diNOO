"""Live board of the hillclimb loop for a terminal: refreshes every 5 s (Ctrl+C to stop).
usage: python loop_status.py"""
import json, os, time
from datetime import datetime
from pathlib import Path

W = Path(os.environ.get("SIITEC_WORK", "C:/Users/zcban/siitec-work"))
KEYS = ("train", "rot", "train16", "rot16", "cv")


def tail(path, n):
    try:
        return path.read_text(encoding="utf-8").splitlines()[-n:]
    except OSError:
        return []


def board():
    try:
        s = json.loads((W / "loop_state.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "waiting for loop_state.json ..."
    now = time.time()
    el = now - s.get("start", now)
    left = s.get("hours", 5) * 3600 - el
    hm = lambda t: f"{int(t // 3600)}:{int(t % 3600 // 60):02d}"
    out = [f"SIITec hillclimb · {datetime.now():%H:%M:%S} · elapsed {hm(el)} · left {hm(max(left, 0))}"
           f" · accepted {s.get('accepted', 0)} · rejected {s.get('rejected', 0)}", ""]
    b = s.get("best", {})
    out.append(f"BEST {s.get('best_version', '?'):10s} " + "  ".join(f"{k}={b[k]:.4f}" for k in KEYS if k in b))
    out.append(f"NOW  {s.get('stage', '')}")
    for j, v in s.get("jobs", {}).items():
        out.append(f"  running {j}: {v['what']} ({int(now - v['since'])} s)")
    out += ["", "-- last decisions (decisions.tsv) --"]
    for line in tail(W / "decisions.tsv", 8):
        c = line.split("\t")
        if len(c) >= 6 and c[0] != "ts":
            out.append(f"{c[0][11:19]} [{c[1]}] {c[2][:70]} -> {c[5][:40]}")
    out += ["", "-- loop.log --"] + [l[:130] for l in tail(W / "loop.log", 12)]
    return "\n".join(out)


if __name__ == "__main__":
    while True:
        os.system("cls" if os.name == "nt" else "clear")
        print(board(), flush=True)
        time.sleep(5)

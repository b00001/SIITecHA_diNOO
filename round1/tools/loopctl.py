"""State of the hillclimb loop in one place ($SIITEC_WORK/loop_state.json) plus its two logs.
  loopctl.py init HOURS 'train=..;rot=..;train16=..;rot16=..;cv=..'   start the clock and record the baseline as best
  loopctl.py stage "text"                 what the loop is doing now (also a line in loop.log)
  loopctl.py job ID "what"  /  loopctl.py done ID       a running job (shown with its age) / finished
  loopctl.py best 'train=..;...' VERSION  a new accepted best
  loopctl.py decide PHASE "decision" "why" "evidence" "result"   one row in decisions.tsv (show-me-your-work format)
  loopctl.py log "text"                   a line in loop.log"""
import json, os, sys, time
from datetime import datetime
from pathlib import Path

W = Path(os.environ.get("SIITEC_WORK", "C:/Users/zcban/siitec-work"))
STATE, LOG, DEC = W / "loop_state.json", W / "loop.log", W / "decisions.tsv"


def load():
    return json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}


def save(s):
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, STATE)


def log(text):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"{datetime.now():%H:%M:%S} {text}\n")


def scores(spec):
    return {k: float(v) for k, v in (p.split("=") for p in spec.split(";") if p)}


def cell(x):
    x = " ".join(str(x).split())
    return "'" + x if x[:1] in "=+-@" else x


def main(a):
    s = load()
    if a[0] == "init":
        s = {"start": time.time(), "hours": float(a[1]), "best": scores(a[2]), "best_version": "v2", "stage": "start",
             "jobs": {}, "accepted": 0, "rejected": 0}
        log(f"loop start: {a[1]} h, baseline {a[2]}")
    elif a[0] == "stage":
        s["stage"] = a[1]; log(a[1])
    elif a[0] == "job":
        s.setdefault("jobs", {})[a[1]] = {"what": a[2], "since": time.time()}; log(f"start {a[1]}: {a[2]}")
    elif a[0] == "done":
        j = s.get("jobs", {}).pop(a[1], None)
        log(f"done {a[1]}" + (f" after {int(time.time() - j['since'])} s" if j else ""))
    elif a[0] == "best":
        s["best"], s["best_version"] = scores(a[1]), a[2]; s["accepted"] = s.get("accepted", 0) + 1
        log(f"NEW BEST {a[2]}: {a[1]}")
    elif a[0] == "decide":
        new = not DEC.exists()
        with open(DEC, "a", encoding="utf-8") as f:
            if new:
                f.write("ts\tphase\tdecision\twhy\tevidence\tresult\n")
            f.write("\t".join([datetime.now().isoformat(timespec="seconds")] + [cell(x) for x in a[1:6]]) + "\n")
        if a[5].lower().startswith(("rejected", "reverted", "dropped")):
            s["rejected"] = s.get("rejected", 0) + 1
        log(f"decision [{a[1]}] {a[2]} -> {a[5]}")
    elif a[0] == "log":
        log(a[1])
    save(s)


if __name__ == "__main__":
    main(sys.argv[1:])

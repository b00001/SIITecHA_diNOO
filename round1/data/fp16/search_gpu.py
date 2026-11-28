"""Threshold search for GPU robustness: objective = mean F1 over train/rotated x float32/float16, each with
12 jittered copies (scores x exp(0.03 z), same seeds for every config). Accept a change when the objective rises
>= 0.002 and neither float16 set (noisy) drops. Thresholds only (two-tier low threshold moves with its threshold).
usage: python search_gpu.py FOLDER"""
import sys, copy, json, time, numpy as np, cv2
sys.path.insert(0, "/home/user/work")
import robust
P = sys.argv[1].rstrip("/") + "/"
SRC = open(P + "script.py").read(); B = robust.Bench(open(P + "prompts.txt").read())
def make(cfg):
    ns = {"np": np, "cv2": cv2}; exec(compile(SRC, "<s>", "exec"), ns)
    for k in ("THRESHOLD", "TWO_TIER"): ns[k].clear(); ns[k].update(copy.deepcopy(cfg[k]))
    return ns
base = make({"THRESHOLD": {}, "TWO_TIER": {}})
ns0 = {"np": np, "cv2": cv2}; exec(compile(SRC, "<s>", "exec"), ns0)
cfg = {"THRESHOLD": dict(ns0["THRESHOLD"]), "TWO_TIER": dict(ns0["TWO_TIER"])}
t = time.time(); cur = B.score(make(cfg))
print("start", json.dumps({k: round(v, 4) for k, v in cur.items()}), f"({time.time()-t:.0f}s)", flush=True)
CL = [c for c in cfg["THRESHOLD"]]
log = []
for rnd in range(3):
    changed = False
    for c in CL:
        t0 = cfg["THRESHOLD"][c]; tt = cfg["TWO_TIER"].get(c)
        moves = [(f"threshold x{m}", m, 1.0) for m in (0.8, 0.85, 0.9, 0.95, 1.05, 1.1, 1.15, 1.2, 1.25)]
        if tt: moves += [(f"two-tier low x{m}", 1.0, m) for m in (0.7, 0.85, 1.15, 1.3)]
        best = None
        for desc, m, lm in moves:
            nc = copy.deepcopy(cfg); nc["THRESHOLD"][c] = t0 * m
            if tt: nc["TWO_TIER"][c] = (tt[0] * m * lm, tt[1])
            n = B.score(make(nc))
            ok = (n["objective"] >= cur["objective"] + 0.002 and n["train_fp16_noisy"] >= cur["train_fp16_noisy"] - 1e-9
                  and n["rot_fp16_noisy"] >= cur["rot_fp16_noisy"] - 1e-9)
            if ok and (best is None or n["objective"] > best[1]["objective"]): best = (desc, n, nc)
        if best:
            desc, n, nc = best
            row = dict(cls=c, change=desc, before=round(t0, 5), after=round(nc["THRESHOLD"][c], 5), **{k: round(v, 4) for k, v in n.items()})
            log.append(row); print("ACCEPT", json.dumps(row, ensure_ascii=False), flush=True)
            cfg, cur, changed = nc, n, True
    print(f"round {rnd+1}: objective={cur['objective']:.4f} ({time.time()-t:.0f}s)", flush=True)
    if not changed: break
json.dump(dict(log=log, cfg=cfg, final={k: round(v, 4) for k, v in cur.items()}), open(P + "experiments/search_gpu.json", "w"), ensure_ascii=False, indent=1, default=list)
print("FINAL", json.dumps(cfg, default=list), flush=True)

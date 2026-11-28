import sys, copy, numpy as np
sys.path.insert(0, "/home/user/work")
import h2
P = "/home/user/siteckm/round1/v3/"
ns = h2.load_script(open(P + "script.py").read()); cds = h2.cands(h2.parse(open(P + "prompts.txt").read()))
def ev(): return h2.scores(h2.run(ns, cds))
cur = ev(); print("start", round(cur[2][0], 4), flush=True)
CL = [c for c in h2.CLASSES if c not in ("metal_nut_flip", "hazelnut_print")]
def accept(new, c):
    return (new[2][0] >= cur[2][0] + 0.003 and new[0][1][c]["f1"] >= cur[0][1][c]["f1"] - 1e-9 and new[1][1][c]["f1"] >= cur[1][1][c]["f1"] - 1e-9)
changes = []
def try_set(c, desc, apply, undo):
    global cur
    apply(); new = ev()
    if accept(new, c):
        cur = new; changes.append((c, desc, round(new[2][0], 4))); print("  ACCEPT", c, desc, round(new[2][0], 4), flush=True); return True
    undo(); return False
for rnd in range(2):
    for c in CL:
        # threshold
        t0 = ns["THRESHOLD"][c]
        for m in (0.8, 0.9, 1.1, 1.25):
            if try_set(c, f"thr {t0}->{round(t0*m,4)}", lambda: ns["THRESHOLD"].__setitem__(c, t0 * m), lambda: ns["THRESHOLD"].__setitem__(c, t0)): break
        # two-tier
        tt0 = ns["TWO_TIER"].get(c)
        for lo_m in (0.3, 0.5, 0.7):
            for am in (4, 6, 8, 11, 15):
                t = ns["THRESHOLD"][c]
                def ap(lo_m=lo_m, am=am, t=t): ns["TWO_TIER"][c] = (t * lo_m, am)
                def un(): (ns["TWO_TIER"].__setitem__(c, tt0) if tt0 else ns["TWO_TIER"].pop(c, None))
                if try_set(c, f"two_tier {tt0}->({round(t*lo_m,4)},{am})", ap, un): tt0 = ns["TWO_TIER"][c]
        # top-k
        k0 = ns["TOP_K"].get(c, 1)
        for k in (1, 2, 3):
            if k == k0: continue
            if try_set(c, f"top_k {k0}->{k}", lambda k=k: ns["TOP_K"].__setitem__(c, k), lambda: ns["TOP_K"].__setitem__(c, k0)): break
        # box scale
        b0 = ns["BOX_SCALE"].get(c, 1.0)
        for b in (0.85, 1.2, 1.4):
            if b == b0: continue
            if try_set(c, f"box_scale {b0}->{b}", lambda b=b: ns["BOX_SCALE"].__setitem__(c, b), lambda: ns["BOX_SCALE"].__setitem__(c, b0)): break
    print("round", rnd + 1, "done", round(cur[2][0], 4), flush=True)
print("CHANGES", changes)
print("THRESHOLD", ns["THRESHOLD"]); print("TWO_TIER", ns["TWO_TIER"]); print("TOP_K", ns["TOP_K"]); print("BOX_SCALE", ns["BOX_SCALE"])

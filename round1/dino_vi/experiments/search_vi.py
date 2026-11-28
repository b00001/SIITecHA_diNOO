"""DINO-VI search (copy of dino_v/experiments/search_dv.py). With --rot-only: accept any change that raises the
rotated set by >= 0.002 (train / CV / class F1 ignored) to see how far the rotated set can be pushed.
Otherwise as DINO-V: try one change at a time on top of the current config, keep it only if nothing gets worse.
Accept when  (train +0.002 and rotated not down)  or  (rotated +0.002 and train not down),
the changed class's F1 does not drop on train or rotated, and 2-fold cross-validation does not drop.
usage: python search_dv.py FOLDER  -> prints every accepted change and the final config."""
import sys, copy, json, time
sys.path.insert(0, "/home/user/work")
import h2, cv, siitec_owl as so
P = sys.argv[1].rstrip("/") + "/"
SRC = open(P + "script.py").read(); cds = h2.cands(h2.parse(open(P + "prompts.txt").read()))
KEYS = ["THRESHOLD", "TWO_TIER", "TOP_K", "BOX_SCALE", "SIZE_RANGE", "RADIUS", "STANDOUT"]
base_ns = h2.load_script(SRC)
cfg = {k: copy.deepcopy(base_ns[k]) for k in KEYS}
CL = [c for c in h2.CLASSES if c not in ("metal_nut_flip", "hazelnut_print")]

def make_ns(cf):
    ns = h2.load_script(SRC)
    for k in KEYS: ns[k].clear(); ns[k].update(copy.deepcopy(cf[k]))
    return ns
def ev(cf):
    (s0, p0), (s1, p1), _ = h2.scores(h2.run(make_ns(cf), cds)); return s0, s1, p0, p1
def cv_of(cf):
    allr, allf = [], []
    for k in (0, 1):
        tr = [i for i, f in enumerate(cv.FOLD) if f == k]; te = [i for i, f in enumerate(cv.FOLD) if f != k]
        ns = make_ns(cf); cv.tune(ns, cds, tr); r, f = cv.run_idx(ns, cds, te); allr += r; allf += f
    return so.evaluate(allr, allf, h2.CLASSES)[0]

ROT_ONLY = "--rot-only" in sys.argv
t = time.time(); cur = ev(cfg); cur_cv = 0.0 if ROT_ONLY else cv_of(cfg)
print(f"start train={cur[0]:.4f} rot={cur[1]:.4f} cv={cur_cv:.4f}  ({time.time()-t:.0f}s)", flush=True)
log = []
def tryit(c, desc, new_cfg):
    global cfg, cur, cur_cv
    n = ev(new_cfg)
    up = (n[0] >= cur[0] + 0.002 and n[1] >= cur[1] - 1e-9) or (n[1] >= cur[1] + 0.002 and n[0] >= cur[0] - 1e-9)
    if ROT_ONLY:
        if n[1] < cur[1] + 0.002: return False
        row = dict(cls=c, change=desc, train=round(n[0], 4), rot=round(n[1], 4), d_train=round(n[0] - cur[0], 4), d_rot=round(n[1] - cur[1], 4))
        log.append(row); print('ACCEPT ' + json.dumps(row, ensure_ascii=False), flush=True); cfg, cur = new_cfg, n; return True
    cls_ok = n[2][c]["f1"] >= cur[2][c]["f1"] - 1e-9 and n[3][c]["f1"] >= cur[3][c]["f1"] - 1e-9
    if not (up and cls_ok): return False
    ncv = cv_of(new_cfg)
    verdict = ncv >= cur_cv - 1e-9
    row = dict(cls=c, change=desc, train=round(n[0], 4), rot=round(n[1], 4), cv=round(ncv, 4),
               d_train=round(n[0] - cur[0], 4), d_rot=round(n[1] - cur[1], 4), d_cv=round(ncv - cur_cv, 4), accepted=verdict)
    log.append(row); print(("ACCEPT " if verdict else "cv-drop ") + json.dumps(row, ensure_ascii=False), flush=True)
    if verdict: cfg, cur, cur_cv = new_cfg, n, ncv
    return verdict

def moves(c):
    t0 = cfg["THRESHOLD"][c]; tt = cfg["TWO_TIER"].get(c)
    for m in (0.7, 0.8, 0.9, 0.95, 1.05, 1.1, 1.25):
        nc = copy.deepcopy(cfg); nc["THRESHOLD"][c] = t0 * m
        if tt: nc["TWO_TIER"][c] = (tt[0] * m, tt[1])
        yield f"threshold x{m} ({t0:.4g}->{t0*m:.4g})", nc
    for lo in (0.3, 0.5, 0.7):
        for am in (3, 4, 6, 8, 11, 15):
            nc = copy.deepcopy(cfg); nc["TWO_TIER"][c] = (t0 * lo, am)
            yield f"two-tier {tt} -> ({t0*lo:.4g}, {am})", nc
    k0 = cfg["TOP_K"].get(c, 1)
    for k in (1, 2, 3):
        if k != k0:
            nc = copy.deepcopy(cfg); nc["TOP_K"][c] = k; yield f"TOP_K {k0}->{k}", nc
    b0 = cfg["BOX_SCALE"].get(c, 1.0)
    for b in (0.85, 1.15, 1.3, 1.4):
        if b != b0:
            nc = copy.deepcopy(cfg); nc["BOX_SCALE"][c] = b; yield f"BOX_SCALE {b0}->{b}", nc
    lo, hi = cfg["SIZE_RANGE"].get(c, (0.0005, 0.5))
    for nlo, nhi in ((lo * 0.5, hi), (lo * 2, hi), (lo, 0.3), (lo, 0.7), (lo, 0.9)):
        if (nlo, nhi) != (lo, hi):
            nc = copy.deepcopy(cfg); nc["SIZE_RANGE"][c] = (nlo, nhi); yield f"SIZE_RANGE {(lo, hi)}->{(round(nlo,4), nhi)}", nc
    r = cfg["RADIUS"].get(c)
    for nr in ((0.0, 0.45), (0.0, 0.40), (0.08, 0.5), (0.12, 0.45), (0.12, 0.40), (0.18, 0.5)):
        if nr != r:
            nc = copy.deepcopy(cfg); nc["RADIUS"][c] = nr; yield f"RADIUS {r}->{nr}", nc
    s0 = cfg["STANDOUT"].get(c, 0.0)
    for k in (0.3, 0.5, 0.8):
        for m in (0.85, 1.0):
            if k == s0 and m == 1.0: continue
            nc = copy.deepcopy(cfg); nc["STANDOUT"][c] = k; nc["THRESHOLD"][c] = t0 * m
            if tt: nc["TWO_TIER"][c] = (tt[0] * m, tt[1])
            yield f"STANDOUT {s0}->{k}, threshold x{m}", nc

FINE = "--fine" in sys.argv
def fine_moves(c):
    """Second pass: a finer grid, and threshold + two-tier moved together."""
    t0 = cfg["THRESHOLD"][c]; tt = cfg["TWO_TIER"].get(c)
    for m in (0.85, 0.875, 0.925, 0.975, 1.025, 1.075, 1.15):
        for lo in ((None,) if not tt else (None, 0.6, 1.4)):
            nc = copy.deepcopy(cfg); nc["THRESHOLD"][c] = t0 * m
            if tt: nc["TWO_TIER"][c] = (tt[0] * m * (lo or 1.0), tt[1])
            yield f"threshold x{m}" + (f", two-tier low x{lo}" if lo else ""), nc
    for lo in (0.2, 0.4, 0.6, 0.8):
        for am in (2, 5, 7, 10, 12):
            nc = copy.deepcopy(cfg); nc["TWO_TIER"][c] = (t0 * lo, am)
            yield f"two-tier {tt} -> ({t0*lo:.4g}, {am})", nc
    b0 = cfg["BOX_SCALE"].get(c, 1.0)
    for b in (0.9, 1.1, 1.2, 1.5, 1.6):
        if b != b0:
            nc = copy.deepcopy(cfg); nc["BOX_SCALE"][c] = b; yield f"BOX_SCALE {b0}->{b}", nc
    r = cfg["RADIUS"].get(c, (0.0, 0.5))
    for nr in ((r[0], r[1] - 0.03), (r[0], r[1] + 0.03), (r[0] + 0.04, r[1]), (max(0.0, r[0] - 0.04), r[1])):
        nc = copy.deepcopy(cfg); nc["RADIUS"][c] = (round(nr[0], 3), round(nr[1], 3)); yield f"RADIUS {r}->{nc['RADIUS'][c]}", nc
    lo, hi = cfg["SIZE_RANGE"].get(c, (0.0005, 0.5))
    for nlo, nhi in ((lo * 0.7, hi), (lo * 1.4, hi), (lo, hi * 0.8), (lo, min(0.95, hi * 1.2))):
        nc = copy.deepcopy(cfg); nc["SIZE_RANGE"][c] = (round(nlo, 5), round(nhi, 3)); yield f"SIZE_RANGE {(lo, hi)}->{nc['SIZE_RANGE'][c]}", nc
if FINE: moves = fine_moves
if ROT_ONLY:
    _coarse = moves
    def moves(c):
        yield from _coarse(c); yield from fine_moves(c)

for rnd in range(4 if ROT_ONLY else 2):
    changed = False
    for c in CL:
        for desc, nc in list(moves(c)):
            if tryit(c, desc, nc): changed = True; break   # re-generate moves from the new config next round
    print(f"round {rnd+1}: train={cur[0]:.4f} rot={cur[1]:.4f} cv={cur_cv:.4f}  ({time.time()-t:.0f}s)", flush=True)
    if not changed: break
json.dump(dict(log=log, cfg={k: {c: v for c, v in cfg[k].items()} for k in KEYS}), open(P + ("experiments/search_vi_" + ("rot" if ROT_ONLY else "dv") + ("_fine" if FINE else "") + ".json"), "w"),
          ensure_ascii=False, indent=1, default=list)
print("FINAL", json.dumps({k: cfg[k] for k in KEYS}, ensure_ascii=False, default=list), flush=True)

# Replays the v6 tuning steps one at a time on top of v5 and measures train / rotated / pooled / CV,
# then sweeps each class threshold of v7 to show how far the score falls off the chosen value.
import sys, copy, os, json
sys.path.insert(0, "/home/user/work")
import h2, cv
R = "/home/user/siteckm/round1/"
OUT = sys.argv[1]
v6 = open(R + "v6/script.py").read(); pre = v6[:v6.index("\n# ===== v6")]
ns5 = h2.load_script(open(R + "v5/script.py").read())
KEYS = ["THRESHOLD", "TWO_TIER", "BOX_SCALE", "TOP_K", "SIZE_RANGE", "RADIUS"]
st = {k: copy.deepcopy(ns5[k]) for k in KEYS}; st["STANDOUT"] = {}
p5 = open(R + "v5/prompts.txt").read(); p6 = open(R + "v6/prompts.txt").read()
def s_bl(s): s["TWO_TIER"]["bottle_broken_large"] = (0.0039, 3)
def s_cs(s): s["SIZE_RANGE"]["hazelnut_crack"] = (s["SIZE_RANGE"]["hazelnut_crack"][0], 0.9)
def s_cr(s): s["RADIUS"]["metal_nut_color"] = (s["RADIUS"]["metal_nut_color"][0], 0.42)
def s_tk(s): s["TOP_K"]["metal_nut_scratch"] = 2
def s_ct(s): s["THRESHOLD"]["hazelnut_crack"] = 0.28 * 1.1
def s_bp(s): pass
def s_bt(s): s["THRESHOLD"]["metal_nut_bent"] = 0.0544; s["TWO_TIER"]["metal_nut_bent"] = (0.01634238683127572, 6)
def s_so(s): s["STANDOUT"]["metal_nut_color"] = 0.5
def s_co(s): s["THRESHOLD"]["metal_nut_color"] = 0.0442
STEPS = [("v5 (start)", None, p5), ("broken_large: two-tier (0.0039, 3)", s_bl, p5),
         ("crack: max box size 0.5 -> 0.9", s_cs, p5), ("color: max radius 0.5 -> 0.42", s_cr, p5),
         ("scratch: TOP_K 3 -> 2", s_tk, p5), ("crack: threshold 0.28 -> 0.308 (x1.1)", s_ct, p5),
         ("bent: prompt 'a crooked tab' (threshold unchanged)", s_bp, p6),
         ("bent: threshold 0.0486 -> 0.0544 (+ two-tier low)", s_bt, p6),
         ("color: STANDOUT 0.5 (threshold unchanged)", s_so, p6), ("color: threshold 0.052 -> 0.0442", s_co, p6)]
def build(s):
    return pre + "\n# ===== replay\n" + "".join(f"{k}.clear()\n{k}.update({s[k]!r})\n" for k in KEYS) + f"STANDOUT.update({s['STANDOUT']!r})\n"
CDS = {}
def cds_for(p):
    if p not in CDS: CDS[p] = h2.cands(h2.parse(p))
    return CDS[p]
rows = []
for i, (name, fn, p) in enumerate(STEPS):
    if fn: fn(st)
    src = build(st); d = f"{OUT}/steps/{i}/"; os.makedirs(d, exist_ok=True)
    open(d + "script.py", "w").write(src); open(d + "prompts.txt", "w").write(p)
    ns = h2.load_script(src); (s0, p0), (s1, p1), (sp, pp) = h2.scores(h2.run(ns, cds_for(p)))
    cvs, full, per = cv.cv_score(d, verbose=False)
    row = dict(step=i, name=name, train=round(s0, 4), rot=round(s1, 4), pooled=round(sp, 4), cv=round(cvs, 4),
               cls={c: [round(p0[c]["f1"], 3), round(p1[c]["f1"], 3), round(per[c]["f1"], 3)] for c in h2.CLASSES})
    rows.append(row); print(json.dumps(row, ensure_ascii=False), flush=True)
json.dump(rows, open(f"{OUT}/v6steps.json", "w"), ensure_ascii=False, indent=1)
# ---- per-class threshold sweep on v7
src7 = open(R + "v7/script.py").read(); cd7 = cds_for(open(R + "v7/prompts.txt").read())
MULTS = [0.5, 0.7, 0.85, 1.0, 1.18, 1.4, 2.0]; sweep = {}
for c in h2.CLASSES:
    if c in ("metal_nut_flip", "hazelnut_print"): continue
    sweep[c] = []
    for m in MULTS:
        ns = h2.load_script(src7); base = ns["THRESHOLD"][c]; ns["THRESHOLD"][c] = base * m
        tt = ns["TWO_TIER"].get(c)
        if tt: ns["TWO_TIER"][c] = (tt[0] * m, tt[1])
        (s0, p0), (s1, p1), (sp, pp) = h2.scores(h2.run(ns, cd7))
        sweep[c].append(dict(m=m, thr=round(base * m, 4), train=round(s0, 4), rot=round(s1, 4), pooled=round(sp, 4),
                             f1=[round(p0[c]["f1"], 3), round(p1[c]["f1"], 3)], tp=pp[c]["tp"], fp=pp[c]["fp"], fn=pp[c]["fn"]))
    print(c, [(r["m"], r["pooled"], r["f1"]) for r in sweep[c]], flush=True)
json.dump(sweep, open(f"{OUT}/v7sweep.json", "w"), ensure_ascii=False, indent=1)
print("DONE", flush=True)

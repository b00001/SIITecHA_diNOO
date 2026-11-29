"""DINO-VII prompt search on top of DINO-VI's filter.
For each class (one at a time, keeping prompts already accepted):
  1. every candidate prompt (and the current one) gets its own threshold: grid over the class threshold
     (two-tier low threshold and the crack gate move in proportion), scored on 4 sets (train / rotated x
     float32 / float16) by the class's mean F1; pick the middle of the longest run within 0.01 of the best (tune3)
  2. robust objective at the picked threshold: mean F1 over the 4 sets, each with 12 jittered copies (scores x e^(0.03 z))
  3. accept the best candidate if objective >= current + 0.003, none of the 4 exact scores drops, the class F1
     does not drop on any set, and 2-fold CV (thresholds re-tuned on each half) does not drop
usage: python prompt_search.py FOLDER [class,class,...]"""
import sys, os, re, json, copy, time, itertools, tempfile, numpy as np, cv2
sys.path.insert(0, "/home/user/work")
import robust
import siitec_owl as so

P = sys.argv[1].rstrip("/") + "/"
SRC = open(P + "script.py").read()
PROMPTS = open(P + "prompts.txt").read()
CL = robust.CL
GRID = sorted(set(np.round(np.geomspace(0.003, 0.7, 48), 5)))

CANDS = {
    "bottle_broken_small": ["a cracked glass edge", "a jagged glass edge", "a chip", "a small chip", "a chipped rim", "a broken rim",
                            "a notch in the rim", "a damaged rim", "a glass chip", "a nick", "a small crack", "a broken edge"],
    "hazelnut_hole": ["a hole", "a small hole", "a round hole", "a dark round hole", "a bore hole", "a puncture", "a pinhole",
                      "a hole with cracks", "a burrow hole", "a dark spot", "a worm hole"],
    "metal_nut_scratch": ["a scraped mark on a metal surface", "a scratch", "scratch marks", "a scuff mark", "a scraped surface",
                          "abrasion", "a scratched surface", "a worn mark", "a streak", "a gouge", "a thin line"],
    "hazelnut_crack": ["a split shell", "a cracked shell", "an opening in a shell", "a crack", "a broken shell", "a fracture",
                       "a cracked open shell", "a split", "a gap in a shell"],
    "metal_nut_bent": ["a crooked tab", "a bent tab", "a folded tab", "a dented tab", "a misshapen tab", "a bent edge",
                       "a deformed edge", "a twisted tab"],
    "bottle_contamination": ["a dark object", "debris", "a piece of debris", "dirt", "a particle", "a speck", "a foreign particle",
                             "an object inside", "a dark spot", "a fiber"],
    "hazelnut_cut": ["a cut", "a slice", "a gash", "a notch", "a knife cut", "a sliced area", "a cut surface", "a groove"],
    "metal_nut_color": ["a color stain", "a colored spot", "a paint mark", "a red stain", "a blue mark", "discoloration",
                        "a colored mark", "a spot", "a smudge"],
    "bottle_broken_large": ["a broken rim", "a large chip", "a missing piece", "broken glass", "a broken bottle mouth",
                            "a shattered rim", "a large crack", "a cracked rim"],
}
ORDER = ["bottle_broken_small", "hazelnut_hole", "metal_nut_scratch", "hazelnut_crack", "metal_nut_bent",
         "bottle_contamination", "hazelnut_cut", "metal_nut_color", "bottle_broken_large"]
PART = {c: c.split("_")[0] if not c.startswith("metal") else "metal_nut" for c in CL}


def current_prompts(text, c):
    m = re.search(r"^\[" + c + r"\][^\n]*\n(.*?)(?=^\[|\Z)", text, re.S | re.M)
    return [l.split("#", 1)[0].strip() for l in m.group(1).split("\n") if l.split("#", 1)[0].strip()]


def with_prompts(text, c, plist, note):
    """prompts.txt text with class c's prompt lines replaced"""
    m = re.search(r"(^\[" + c + r"\][^\n]*\n)(.*?)(?=^\[|\Z)", text, re.S | re.M)
    body = "".join(f"{p:36s} # {note}\n" for p in plist) + "\n"
    return text[:m.start(2)] + body + text[m.end(2):]


def make_ns(cfg):
    ns = {"np": np, "cv2": cv2}; exec(compile(SRC, "<s>", "exec"), ns)
    for k, v in cfg.items():
        if isinstance(v, dict): ns[k].update(copy.deepcopy(v))
        else: ns[k] = v
    return ns


def with_threshold(cfg, ns0, c, t):
    """cfg copy where class c's threshold is t; two-tier low and crack gate keep their ratio to the threshold"""
    cfg = copy.deepcopy(cfg); t0 = (cfg.get("THRESHOLD") or {}).get(c, ns0["THRESHOLD"][c])
    cfg.setdefault("THRESHOLD", {})[c] = t
    tt = (cfg.get("TWO_TIER") or {}).get(c, ns0["TWO_TIER"].get(c))
    if tt: cfg.setdefault("TWO_TIER", {})[c] = (tt[0] * t / t0, tt[1])
    if c == "hazelnut_crack":
        g = cfg.get("CRACK_GATE", ns0["CRACK_GATE"]); cfg["CRACK_GATE"] = (g[0] * t / t0, g[1])
    return cfg


def part_f1(bench, ns, c):
    """class c's F1 on the 4 exact sets, running my_filter only on pictures of c's part"""
    out = []
    for (s, prec), cd in bench.base.items():
        recs, imgs = robust.SETS[s]
        idx = [i for i, r in enumerate(recs) if r["category"] == PART[c]]
        found = [so.check_detections(ns["my_filter"](imgs[i], [dict(d, box=list(d["box"])) for d in cd[i]]), recs[i]["file"]) for i in idx]
        out.append(so.evaluate([recs[i] for i in idx], found, CL)[1][c]["f1"])
    return out


def tune(bench, cfg, ns0, c):
    res = []
    for t in GRID:
        res.append((float(np.mean(part_f1(bench, make_ns(with_threshold(cfg, ns0, c, t)), c))), t))
    best = max(r[0] for r in res); good = [r[0] >= best - 0.01 for r in res]
    runs, i = [], 0
    while i < len(res):
        if good[i]:
            j = i
            while j + 1 < len(res) and good[j + 1]: j += 1
            runs.append((i, j)); i = j + 1
        else: i += 1
    i, j = max(runs, key=lambda r: (r[1] - r[0], max(res[k][0] for k in range(r[0], r[1] + 1))))
    return res[(i + j) // 2][1], best, (res[i][1], res[j][1])


def cv_of(prompts_text, cfg):
    """2-fold CV (cv.py) of the script with cfg written into a temporary copy"""
    import cv as cvmod
    d = tempfile.mkdtemp(prefix="dv7_", dir="/home/user/work")
    over = "\n# ===== search override\n" + "".join(
        f"{k}.update({v!r})\n" if isinstance(v, dict) else f"{k} = {v!r}\n" for k, v in cfg.items())
    open(d + "/script.py", "w").write(SRC + over); open(d + "/prompts.txt", "w").write(prompts_text)
    return cvmod.cv_score(d + "/", verbose=False)[0]


def row_of(r, c):
    keys = ["train_fp32", "rot_fp32", "train_fp16", "rot_fp16"]
    return {k: round(r[k], 4) for k in keys + ["objective"]} | {"cls": [round(r[k + "_cls"][c], 3) for k in keys]}


if __name__ == "__main__":
    only = sys.argv[2].split(",") if len(sys.argv) > 2 else ORDER
    t_start = time.time()
    ns0 = make_ns({}); cfg = {}; prompts = PROMPTS
    bench = robust.Bench(prompts)
    cur = bench.score(make_ns(cfg), per_class=True)
    cur_cv = cv_of(prompts, cfg)
    print("start", json.dumps({k: round(v, 4) for k, v in cur.items() if not k.endswith("_cls")}), f"cv={cur_cv:.4f}", flush=True)
    log = []
    for c in only:
        base_list = current_prompts(prompts, c)
        trials = [("current", base_list)] + [("cand", [p]) for p in CANDS[c]]
        results = []
        for kind, plist in trials:
            ptxt = with_prompts(prompts, c, plist, "DINO-VII search")
            b = robust.Bench(ptxt)
            t, best, plateau = tune(b, cfg, ns0, c)
            ncfg = with_threshold(cfg, ns0, c, t)
            r = b.score(make_ns(ncfg), per_class=True)
            results.append(dict(prompts=plist, kind=kind, thr=t, plateau=plateau, best_mean_f1=round(best, 3), cfg=ncfg, text=ptxt, r=r))
            print(f"  {c:22s} {' + '.join(plist):40s} thr {t:<8} plateau {plateau[0]}-{plateau[1]} "
                  f"obj {r['objective']:.4f} " + json.dumps(row_of(r, c)["cls"]), flush=True)
        singles = sorted([x for x in results if x["kind"] == "cand"], key=lambda x: -x["r"]["objective"])[:2]
        if len(singles) == 2:
            plist = singles[0]["prompts"] + singles[1]["prompts"]
            ptxt = with_prompts(prompts, c, plist, "DINO-VII search")
            b = robust.Bench(ptxt); t, best, plateau = tune(b, cfg, ns0, c); ncfg = with_threshold(cfg, ns0, c, t)
            r = b.score(make_ns(ncfg), per_class=True)
            results.append(dict(prompts=plist, kind="pair", thr=t, plateau=plateau, best_mean_f1=round(best, 3), cfg=ncfg, text=ptxt, r=r))
            print(f"  {c:22s} {' + '.join(plist):40s} thr {t:<8} obj {r['objective']:.4f} " + json.dumps(row_of(r, c)["cls"]), flush=True)
        keys = ["train_fp32", "rot_fp32", "train_fp16", "rot_fp16"]
        ok = [x for x in results if x["kind"] != "current"
              and x["r"]["objective"] >= cur["objective"] + 0.003
              and all(x["r"][k] >= cur[k] - 1e-9 for k in keys)
              and all(x["r"][k + "_cls"][c] >= cur[k + "_cls"][c] - 1e-9 for k in keys)]
        decision = None
        for x in sorted(ok, key=lambda x: -x["r"]["objective"])[:2]:
            ncv = cv_of(x["text"], x["cfg"])
            print(f"  -> candidate {x['prompts']} obj {x['r']['objective']:.4f} cv {ncv:.4f} (current {cur_cv:.4f})", flush=True)
            if ncv >= cur_cv - 1e-9:
                decision = x; decision["cv"] = ncv; break
        log.append(dict(cls=c, current=base_list, tried=[dict(prompts=x["prompts"], kind=x["kind"], thr=x["thr"], plateau=x["plateau"],
                        **row_of(x["r"], c)) for x in results],
                        accepted=dict(prompts=decision["prompts"], thr=decision["thr"], cv=round(decision["cv"], 4), **row_of(decision["r"], c)) if decision else None))
        if decision:
            prompts, cfg, cur, cur_cv = decision["text"], decision["cfg"], decision["r"], decision["cv"]
            print(f"ACCEPT {c}: {decision['prompts']} thr {decision['thr']} obj {cur['objective']:.4f} cv {cur_cv:.4f}", flush=True)
        else:
            print(f"KEEP {c}: {base_list}", flush=True)
        json.dump(dict(log=log, cfg=cfg, prompts=prompts), open(P + "experiments/prompt_search.json", "w"), ensure_ascii=False, indent=1, default=list)
    print("FINAL", json.dumps(cfg, default=list), f"({time.time() - t_start:.0f}s)", flush=True)

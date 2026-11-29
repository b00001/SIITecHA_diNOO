"""Which pictures change between two setting overrides, and how (hit / false alarm per changed box).
usage: python diffcfg.py FOLDER 'SPEC_A' 'SPEC_B'   (spec as in sweep2.py; '' = as is)"""
import ast, sys
import h2, siitec_owl as so

P = sys.argv[1].rstrip("/\\") + "/"
src = open(P + "script.py", encoding="utf-8").read()
cds = h2.cands(h2.parse(open(P + "prompts.txt", encoding="utf-8").read()))


def run(spec):
    ns = h2.load_script(src)
    for part in filter(None, spec.strip().split(";")):
        k, v = part.split("=", 1)
        ns[k.strip()] = ast.literal_eval(v.strip())
    return h2.run(ns, cds)


A, B = run(sys.argv[2]), run(sys.argv[3])
key = lambda d: (d["label"], tuple(round(float(v), 1) for v in d["box"]))
for S, fa, fb in zip(h2.SETS, A, B):
    for r, a, b in zip(S["recs"], fa, fb):
        ka, kb = {key(d): d for d in a}, {key(d): d for d in b}
        if ka.keys() == kb.keys():
            continue
        truth = [g["label"] for g in r["boxes"]] or ["good"]
        for tag, only in (("only A", ka.keys() - kb.keys()), ("only B", kb.keys() - ka.keys())):
            for k in only:
                d = (ka if tag == "only A" else kb)[k]
                best = max((so._iou(d["box"], g["box"]) for g in r["boxes"] if g["label"] == d["label"]), default=0.0)
                print(f"{S['name'][14:]:5s} {r['file']} truth={truth} {tag}: {d['label']} s={d['score']:.3f} "
                      f"IoU with same-label answer={best:.2f} box={[round(v) for v in d['box']]}")

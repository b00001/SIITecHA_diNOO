"""Many setting overrides on train / rot in one process (OWLv2 candidates and OpenCV maps computed once).
usage: python sweep2.py FOLDER 'NAME=value' 'NAME=value;NAME2=value' ...   (python literals; ';' joins overrides; '' = as is)
H2_FP16=1 → the float16 caches. Prints train / rot / pooled and boxes not given by OWLv2 (must be 0)."""
import ast, sys
import h2

P = sys.argv[1].rstrip("/\\") + "/"
src = open(P + "script.py", encoding="utf-8").read()
cds = h2.cands(h2.parse(open(P + "prompts.txt", encoding="utf-8").read()))
store = {}
for spec in [s.strip() for s in sys.argv[2:]] or [""]:
    ns = h2.load_script(src)
    if "_STORE" in ns:
        ns["_STORE"] = store
    for part in filter(None, spec.split(";")):
        k, v = part.split("=", 1)
        ns[k.strip()] = ast.literal_eval(v.strip())
    founds = h2.run(ns, cds)
    invented = sum(tuple(round(float(v), 3) for v in d["box"]) not in {tuple(round(float(v), 3) for v in c["box"]) for c in ds}
                   for cd, f in zip(cds, founds) for ds, out in zip(cd, f) for d in out)
    (s0, p0), (s1, p1), (sp, _) = h2.scores(founds)
    print(f"{spec or '(as is)':60s} train={s0:.4f} rot={s1:.4f} pooled={sp:.4f} invented={invented}", flush=True)

"""Evaluate a list of config overrides on train / rotated (fast, no CV).
usage: python sweep.py FOLDER 'NAME=value' 'NAME=value;NAME2=value' ...   (python literals; ';' joins overrides)"""
import sys, ast
sys.path.insert(0, "/home/user/work")
import h2
P = sys.argv[1].rstrip("/") + "/"
src = open(P + "script.py").read(); cds = h2.cands(h2.parse(open(P + "prompts.txt").read()))
for spec in sys.argv[2:]:
    ns = h2.load_script(src)
    for part in filter(None, spec.split(";")):
        k, v = part.split("=", 1); ns[k.strip()] = ast.literal_eval(v.strip())
    (s0, p0), (s1, p1), (sp, _) = h2.scores(h2.run(ns, cds))
    print(f"{spec:45s} train={s0:.4f} rot={s1:.4f} pooled={sp:.4f}", flush=True)

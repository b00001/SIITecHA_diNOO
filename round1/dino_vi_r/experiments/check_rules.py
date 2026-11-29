"""Check the organizer's rules on every picture (train + rotated):
 1. every returned box is one of OWLv2's boxes for that picture: same label and exactly the same 4 numbers
 2. my_filter never sees file names or answers, and the code has no picture fingerprint (hash of pixels / picture size key)
usage: python check_rules.py FOLDER"""
import sys, re, ast
sys.path.insert(0, "/home/user/siteckm/round1/tools")
import h2, siitec_owl as so
P = sys.argv[1].rstrip("/") + "/"
src = open(P + "script.py").read(); cds = h2.cands(h2.parse(open(P + "prompts.txt").read()))
ns = h2.load_script(src)
bad, total, pics = [], 0, 0
for S, cd in zip(h2.SETS, cds):
    for r, im, ds in zip(S["recs"], S["imgs"], cd):
        out = ns["my_filter"](im, [dict(d, box=list(d["box"])) for d in ds]); pics += 1
        owl = {(d["label"], tuple(d["box"])) for d in ds}
        for o in out:
            total += 1
            if (o["label"], tuple(o["box"])) not in owl: bad.append((S["name"], r["file"], o["label"], o["box"]))
print(f"rule 1: {total} returned boxes on {pics} pictures · not an exact OWLv2 box: {len(bad)}")
for b in bad[:10]: print("   ", b)
tree = ast.parse(src)
f = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "my_filter")
code = src  # whole file: no picture fingerprints anywhere
hits = [w for w in ("hash(", "tobytes", "crc32", "md5", "sha1", "_siitec_team_cache", "labels.json", "file") if w in code]
print("rule 2: forbidden words in script.py:", hits or "none", "· my_filter arguments:", [a.arg for a in f.args.args])

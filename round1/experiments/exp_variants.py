from harness import *
P = "/home/user/siteckm/round1/"
prompts = parse(open(P + "prompts.txt").read())
src = open(P + "script.py").read()
cd = candidates(prompts)
def ev(name, s_):
    ns = load_script(s_); s, per = score(run_filter(cd, ns["my_filter"]))
    print(f"{name:40s} {s:.4f}  " + " ".join(f"{per[c]['f1']:.2f}" for c in CLASSES))
ev("A full (one class by ratio)", src)
ev("B no one-class step", src.replace("    best = max(by_class", "    return [d for v in by_class.values() for d in v]\n    best = max(by_class"))
ev("C one class by raw score", src.replace("by_class[c][0][\"score\"] / THRESHOLD[c]", "by_class[c][0][\"score\"]"))
ev("D one class by sqrt ratio", src.replace("by_class[c][0][\"score\"] / THRESHOLD[c]", "(by_class[c][0][\"score\"] - THRESHOLD[c])"))

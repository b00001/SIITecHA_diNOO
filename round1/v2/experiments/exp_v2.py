import sys
from harness import *
P = "/home/user/siteckm/round1/v2/"
prompts = parse(open(P + "prompts.txt").read())
cd = candidates(prompts)
src = open(P + "script.py").read()
def ev(name, s_):
    ns = load_script(s_); s, per = score(run_filter(cd, ns["my_filter"]))
    print(f"{name:34s} {s:.4f}  " + " ".join(f"{per[c]['f1']:.2f}" for c in CLASSES), flush=True); return per
if __name__ == "__main__":
    for mode in ["owl", "both", "cv"]:
        per = ev("PRINT_MODE=" + mode, src.replace('PRINT_MODE = "cv"', f'PRINT_MODE = "{mode}"'))
    report(per)

import sys
from harness import *
prompts = parse(open(sys.argv[1]).read())
ns = load_script(open(sys.argv[2]).read())
s, per = score(run_filter(candidates(prompts), ns["my_filter"]))
print("SCORE", round(s, 4)); report(per)

from harness import *
prompts = {c: [ui.App._default_prompt(c)] for c in CLASSES}
ns = load_script(ui.SCRIPT_TEMPLATE)
cd = candidates(prompts)
s, per = score(run_filter(cd, ns["my_filter"]))
print("baseline", round(s, 4)); report(per)

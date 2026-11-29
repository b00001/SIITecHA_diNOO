"""Markdown tables of every prompt tried (prompt_search_part*.json)."""
import json, glob
print("| แบบ | คำ | เกณฑ์ (จูนใหม่) | คะแนนเฉลี่ยแบบทน | F1 ของแบบนั้น: ฝึก32 / หมุน32 / ฝึก16 / หมุน16 |")
print("|---|---|---|---|---|")
for f in sorted(glob.glob("prompt_search_part*.json")):
    for x in json.load(open(f))["log"]:
        for t in sorted(x["tried"], key=lambda t: -t["objective"]):
            mark = "**" if t["kind"] == "current" else ""
            name = " + ".join(f"`{p}`" for p in t["prompts"]) + (" (เดิม)" if t["kind"] == "current" else "")
            print(f"| {x['cls'].split('_', 1)[1] if not x['cls'].startswith('metal') else x['cls'][10:]} | {mark}{name}{mark} | {t['thr']} | {t['objective']:.4f} | "
                  + " / ".join(f"{v:.2f}" for v in t["cls"]) + " |")
        print(f"| | → {'รับ ' + str(x['accepted']['prompts']) if x['accepted'] else 'คงคำเดิม'} | | | |")

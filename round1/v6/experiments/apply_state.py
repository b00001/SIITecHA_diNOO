import sys, json
P = sys.argv[1]; st = json.load(open(sys.argv[2]))
src = open(P + "script.py").read()
marker = "\n# ===== v6: ค่าที่จูนบนชุดฝึกอย่างเดียว (เวอร์ชันคะแนนชุดฝึกสูงสุด — overfit มากกว่า v5) =====\n"
if marker in src: src = src[:src.index(marker)]
def tup(d): return {k: (tuple(v) if isinstance(v, list) else v) for k, v in d.items()}
lines = [marker]
for k in ("THRESHOLD", "TWO_TIER", "BOX_SCALE", "TOP_K", "SECOND_MULT", "SIZE_RANGE", "RADIUS", "WBF_PER"):
    v = tup(st[k]); lines.append(f"{k}.clear()\n{k}.update({v!r})\n")
lines.append(f"WBF_CLASSES = {tuple(st['WBF_CLASSES'])!r}\n")
open(P + "script.py", "w").write(src.rstrip("\n") + "\n" + "".join(lines))
print("applied")

"""Every measured attempt in one table: each try folder's sweep.txt / sweep2.txt / cv.txt rows, with the round it
belonged to and the coder's one-line summary. usage: python collect_sweeps.py OUT_DIR   (reads $SIITEC_WORK/try)"""
import csv, os, re, sys
from pathlib import Path

W = Path(os.environ.get("SIITEC_WORK", "C:/Users/zcban/siitec-work"))
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
ROUND = {"r": "round 3", "s": "round 4", "t": "round 5", "u": "round 6", "v": "round 7", "w": "round 7", "n": "round 2",
         "h": "round 1", "a": "round 1"}
SCORE = re.compile(r"train=([\d.]+)\s+rot=([\d.]+)(?:\s+train16=([\d.]+)\s+rot16=([\d.]+))?")
rows = []
for d in sorted(p for p in (W / "try").iterdir() if p.is_dir()):
    summary = ""
    if (d / "agy.md").exists():
        summary = next((l[8:].strip() for l in reversed((d / "agy.md").read_text(encoding="utf-8", errors="replace").splitlines())
                        if l.startswith("SUMMARY:")), "")
    rnd = "combined" if "combo" in d.name or d.name in ("r6_clean", "debt") else ROUND.get(d.name[0], "")
    for fname in ("sweep.txt", "sweep2.txt"):
        f = d / fname
        if not f.exists():
            continue
        for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
            m = SCORE.search(line)
            if m:
                spec = line[:m.start()].strip()
                rows.append({"attempt": d.name, "round": rnd, "kind": "offline sweep", "settings": spec,
                             "train": m.group(1), "rot": m.group(2), "train16": m.group(3) or "", "rot16": m.group(4) or "",
                             "cv": "", "var": "", "summary": summary})
            elif "score=" in line and line.lstrip().startswith(("var", d.name)):
                v = re.search(r"score=([\d.]+)", line)
                rows.append({"attempt": d.name, "round": rnd, "kind": "variant set " + ("fp16" if "16" in line.split()[0] else "fp32"),
                             "settings": line.split("score=")[0].split(d.name, 1)[-1].strip(), "train": "", "rot": "",
                             "train16": "", "rot16": "", "cv": "", "var": v.group(1), "summary": summary})
    if (d / "cv.txt").exists():
        m = re.search(r"CV=([\d.]+)", (d / "cv.txt").read_text(encoding="utf-8", errors="replace"))
        if m:
            rows.append({"attempt": d.name, "round": rnd, "kind": "2-fold CV", "settings": "(as is)", "train": "", "rot": "",
                         "train16": "", "rot16": "", "cv": m.group(1), "var": "", "summary": summary})
with open(OUT / "all_sweeps.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f"wrote {OUT / 'all_sweeps.csv'}: {len(rows)} rows from {len({r['attempt'] for r in rows})} attempts")

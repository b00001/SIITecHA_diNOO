"""F1 of every version on every set, overall and per class, from one command, so the history is measured the same way.
usage: python version_table.py OUT_DIR
Versions: the folders under round1/ that hold script.py + prompts.txt, plus every committed DINO-VII / DINO-VIII
script (git history). Sets: train and rot (fp32 + fp16) and the held-out variant set (fp32 + fp16).
Candidates per prompt set come from $SIITEC_WORK/analysis (made by errors.py / set_cands.py); a missing one is
built with set_cands.py in the GPU venv. Writes versions.csv (one row per version x set) and versions.md."""
import csv, hashlib, json, os, subprocess, sys, time
from pathlib import Path
import cv2, numpy as np

REPO = Path(__file__).resolve().parents[2]
W = Path(os.environ.get("SIITEC_WORK", "C:/Users/zcban/siitec-work"))
ORG = os.environ.get("SIITEC_ORG", "C:/Users/zcban/siitec-org")
GPU_PY = os.environ.get("SIITEC_FP16_PY", "C:/Users/zcban/siitec-venv-gpu/Scripts/python.exe")
sys.path.insert(0, ORG)
import siitec_owl as so

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
VC = W / "analysis" / "version_cands"; VC.mkdir(parents=True, exist_ok=True)
SETS = [("train", "siitec_round1_train", ""), ("rot", "siitec_round1_rot", ""), ("train16", "siitec_round1_train", "_16"),
        ("rot16", "siitec_round1_rot", "_16"), ("var", "siitec_round1_var", ""), ("var16", "siitec_round1_var", "_16")]
git = lambda *a: subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True, encoding="utf-8").stdout


def versions():
    vs = []
    for d in sorted([REPO / "round1"] + [p for p in (REPO / "round1").iterdir() if p.is_dir()]):
        if (d / "script.py").exists() and (d / "prompts.txt").exists():
            name = "draft (round1/)" if d.name == "round1" else d.name
            vs.append((name, "folder " + str(d.relative_to(REPO)), (d / "script.py").read_text(encoding="utf-8"),
                       (d / "prompts.txt").read_text(encoding="utf-8")))
    for path in ("round1/dino_vii", "round1/dino_viii"):
        for line in reversed(git("log", "--format=%h %s", "--", f"{path}/script.py").splitlines()):
            h, subj = line.split(" ", 1)
            if not subj.startswith(("DINO-VII", "DINO-VIII")) or "docstring" in subj or "Colab export" in subj:
                continue
            src, pr = git("show", f"{h}:{path}/script.py"), git("show", f"{h}:{path}/prompts.txt")
            if src and pr:
                vs.append((subj.split(":")[0], f"git {h} {path}", src, pr))
    return vs


def cands_for(prompts, set_name, folder_set, suf):
    tag = hashlib.sha1(prompts.replace("\r\n", "\n").encode()).hexdigest()[:10]
    if folder_set in ("siitec_round1_train", "siitec_round1_rot"):
        f = W / "analysis" / f"cands_{tag}{suf}.json"
        if f.exists():
            return json.load(open(f))[folder_set]
    if folder_set == "siitec_round1_var" and tag == "d927dfea3d":
        return next(iter(json.load(open(W / "analysis" / f"var_cands{suf}.json")).values()))
    f = VC / f"{tag}_{folder_set}{suf}.json"
    if not f.exists():
        pdir = VC / f"prompts_{tag}"; pdir.mkdir(exist_ok=True)
        (pdir / "prompts.txt").write_text(prompts, encoding="utf-8")
        cmd = [GPU_PY, str(REPO / "round1/tools/set_cands.py"), str(W / folder_set), str(pdir), str(f)] + (["--fp16"] if suf else [])
        print("  OWLv2:", tag, folder_set, suf or "fp32", flush=True)
        subprocess.run(cmd, check=True, capture_output=True)
    return next(iter(json.load(open(f)).values()))


imgs, recs = {}, {}
for _, st, _ in SETS:
    if st not in imgs:
        recs[st] = json.load(open(W / st / "labels.json"))
        imgs[st] = [cv2.cvtColor(cv2.imread(str(W / st / "images" / r["file"])), cv2.COLOR_BGR2RGB) for r in recs[st]["images"]]
CLASSES = recs["siitec_round1_train"]["classes"]
rows = []
for name, source, src, prompts in versions():
    t0 = time.time()
    for set_name, st, suf in SETS:
        ns = {"np": np, "cv2": cv2}
        try:
            exec(compile(src, "<script>", "exec"), ns)
        except Exception as e:
            print(f"{name}: does not load ({e})"); break
        if "_STORE" in ns:
            ns["_STORE"] = {}
        cands = cands_for(prompts, set_name, st, suf)
        found, errs, invented = [], 0, 0
        for r, img in zip(recs[st]["images"], imgs[st]):
            ds = cands.get(r["file"], [])
            given = {tuple(float(v) for v in d["box"]) for d in ds}
            try:
                out = so.check_detections(ns["my_filter"](img, [dict(d, box=list(d["box"])) for d in ds]), r["file"])
            except Exception:
                errs += 1; out = []
            invented += sum(tuple(float(v) for v in d["box"]) not in given for d in out)
            found.append(out)
        total, per, _ = so.evaluate(recs[st]["images"], found, CLASSES)
        rows.append({"version": name, "source": source, "set": set_name, "score": round(total, 4), "errors": errs,
                     "boxes_not_owlv2": invented, **{c: round(per[c]["f1"], 4) for c in CLASSES}})
    print(f"{name:12s} {source:40s} " + " ".join(f"{r['set']}={r['score']:.4f}" for r in rows if r["source"] == source)
          + f"  ({time.time() - t0:.0f}s)", flush=True)
with open(OUT / "versions.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
lines = ["| version | source | " + " | ".join(s for s, _, _ in SETS) + " | boxes not OWLv2 (train) |", "|" + "---|" * (len(SETS) + 3)]
for source in dict.fromkeys(r["source"] for r in rows):
    rs = {r["set"]: r for r in rows if r["source"] == source}
    first = next(iter(rs.values()))
    lines.append(f"| {first['version']} | {source} | " + " | ".join(f"{rs[s]['score']:.4f}" if s in rs else "" for s, _, _ in SETS)
                 + f" | {rs.get('train', first)['boxes_not_owlv2']} |")
(OUT / "versions.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("wrote", OUT / "versions.csv", "and versions.md")

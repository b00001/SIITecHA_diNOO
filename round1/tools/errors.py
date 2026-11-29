"""Every error of a script folder on train and rot, and every OWLv2 candidate per picture, for offline analysis.
usage: python errors.py FOLDER
  prints one line per error; writes $SIITEC_WORK/analysis/<folder>_errors.json and <folder>_cands.json
  FN: best same-class candidate (rank, score, IoU) and best candidate of any class · FP: best answer it overlaps"""
import json, os, sys
import h2, siitec_owl as so

P = sys.argv[1].rstrip("/\\") + "/"
name = os.path.basename(P.rstrip("/\\"))
ns = h2.load_script(open(P + "script.py", encoding="utf-8").read())
cds = h2.cands(h2.parse(open(P + "prompts.txt", encoding="utf-8").read()))
founds = h2.run(ns, cds)
out = h2.W / "analysis"
out.mkdir(exist_ok=True)


def best(cands, box):
    """(rank, label, score, IoU) of the candidate overlapping box most, or None."""
    rows = [(k + 1, d["label"], d["score"], so._iou(d["box"], box)) for k, d in enumerate(cands)]
    return max(rows, key=lambda t: t[3], default=None)


errors, dump = [], {}
for S, cd, fd in zip(h2.SETS, cds, founds):
    dump[S["name"]] = {r["file"]: ds for r, ds in zip(S["recs"], cd)}
    for r, ds, f in zip(S["recs"], cd, fd):
        truth = [g["label"] for g in r["boxes"]] or ["good"]
        for c in h2.CLASSES:
            fc = [d for d in f if d["label"] == c]
            gc = [g for g in r["boxes"] if g["label"] == c]
            if not fc and not gc:
                continue
            fh, ah = so.match(fc, gc)
            same = sorted([d for d in ds if d["label"] == c], key=lambda d: -d["score"])
            for g, hit in zip(gc, ah):
                if not hit:
                    errors.append(dict(set=S["name"], file=r["file"], cls=c, kind="FN", box=g["box"], truth=truth,
                                       same=best(same, g["box"]), any=best(ds, g["box"])))
            for d, hit in zip(fc, fh):
                if not hit:
                    ov = max(((so._iou(d["box"], g["box"]), g["label"]) for g in r["boxes"]), default=(0.0, "good"))
                    errors.append(dict(set=S["name"], file=r["file"], cls=c, kind="FP", box=d["box"], score=d["score"],
                                       truth=truth, overlaps=[round(ov[0], 2), ov[1]]))

for e in sorted(errors, key=lambda e: (e["cls"], e["file"], e["set"])):
    tag = "train" if e["set"].endswith("train") else "rot"
    if e["kind"] == "FN":
        s, a = e["same"], e["any"]
        print(f"{e['cls']:22s} FN {tag:5s} {e['file']}  same-class best: "
              f"{'none' if not s else f'#{s[0]} s={s[2]:.3f} IoU={s[3]:.2f}'}  any-class best: "
              f"{'none' if not a else f'{a[1]} s={a[2]:.3f} IoU={a[3]:.2f}'}")
    else:
        print(f"{e['cls']:22s} FP {tag:5s} {e['file']}  s={e['score']:.3f} truth={e['truth']} best overlap={e['overlaps']}")
suffix = "_16" if h2.FP16 else ""
json.dump(errors, open(out / f"{name}_errors{suffix}.json", "w"), indent=0)
json.dump(dump, open(out / f"{name}_cands{suffix}.json", "w"))
# candidates depend only on prompts.txt (and fp32/fp16): offline_sim.py finds them by this fingerprint
import hashlib
tag = hashlib.sha1(open(P + "prompts.txt", "rb").read().replace(b"\r\n", b"\n")).hexdigest()[:10]
json.dump(dump, open(out / f"cands_{tag}{suffix}.json", "w"))
print(f"{len(errors)} errors · wrote {out / (name + '_errors' + suffix + '.json')}, _cands{suffix}.json, cands_{tag}{suffix}.json")

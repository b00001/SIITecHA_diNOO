"""One command for every hillclimb attempt: train / rot / pooled, 2-fold CV, float16 train / rot, and the rule-1 check
(every box my_filter returns must be one of the OWLv2 boxes it was given, unchanged).
usage: python evaluate.py FOLDER [--no-cv] [--no-fp16] [--log ID "hypothesis"]
  fp32 caches (cache.pt, cache_rot.pt) and fp16 caches (cache16*.pt) are loaded in separate processes: 8 GB RAM."""
import json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(os.environ.get("SIITEC_WORK", "."), "decision.tsv")


def measure(folder, with_cv):
    import h2, cv, siitec_owl as so
    P = folder.rstrip("/\\") + "/"
    src = open(P + "script.py", encoding="utf-8").read()
    ns = h2.load_script(src)
    cds = h2.cands(h2.parse(open(P + "prompts.txt", encoding="utf-8").read()))
    invented, founds = 0, []
    for S, cd in zip(h2.SETS, cds):
        f = []
        for im, r, ds in zip(S["imgs"], S["recs"], cd):
            given = [tuple(round(v, 3) for v in d["box"]) for d in ds]
            out = so.check_detections(ns["my_filter"](im, [dict(d, box=list(d["box"])) for d in ds]), r["file"])
            invented += sum(tuple(round(float(v), 3) for v in d["box"]) not in given for d in out)
            f.append(out)
        founds.append(f)
    (s0, p0), (s1, p1), (sp, pp) = h2.scores(founds)
    res = dict(train=round(s0, 4), rot=round(s1, 4), pooled=round(sp, 4), invented_boxes=invented,
               cls={c: [round(p0[c]["f1"], 3), round(p1[c]["f1"], 3)] for c in h2.CLASSES})
    if with_cv:
        res["cv"] = round(cv.cv_score(P, verbose=False)[0], 4)
    return res


def main():
    args = sys.argv[1:]
    if args and args[0] == "--inner":
        print("RESULT " + json.dumps(measure(args[1], "--cv" in args)), flush=True)
        return
    folder = args[0]
    t0 = time.time()

    def inner(fp16, cv_flag):
        env = dict(os.environ, H2_FP16="1" if fp16 else "0", PYTHONUTF8="1")
        env["PYTHONPATH"] = HERE + os.pathsep + env.get("PYTHONPATH", "")
        py = os.environ.get("SIITEC_FP16_PY", sys.executable) if fp16 else sys.executable   # fp16 runs on the GPU venv
        cmd = [py, os.path.abspath(__file__), "--inner", folder] + (["--cv"] if cv_flag else [])
        out = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8")
        line = [l for l in out.stdout.splitlines() if l.startswith("RESULT ")]
        if not line:
            sys.exit(f"inner run failed (fp16={fp16}):\n{out.stdout[-2000:]}\n{out.stderr[-4000:]}")
        return json.loads(line[0][7:])

    r = inner(False, "--no-cv" not in args)
    if "--no-fp16" not in args:
        r16 = inner(True, False)
        r.update(train16=r16["train"], rot16=r16["rot"], invented_boxes=r["invented_boxes"] + r16["invented_boxes"])
    r["seconds"] = round(time.time() - t0)
    print(json.dumps(r, ensure_ascii=False, indent=1))
    if "--log" in args:
        i = args.index("--log")
        new = not os.path.exists(LOG)
        with open(LOG, "a", encoding="utf-8") as fh:
            if new:
                fh.write("id\tfolder\thypothesis\ttrain\trot\tcv\ttrain16\trot16\tinvented\tverdict\n")
            fh.write("\t".join(str(x) for x in (args[i + 1], folder, args[i + 2], r["train"], r["rot"], r.get("cv", ""),
                                                 r.get("train16", ""), r.get("rot16", ""), r["invented_boxes"], "")) + "\n")


if __name__ == "__main__":
    main()

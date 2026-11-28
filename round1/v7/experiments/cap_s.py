import sys
sys.path.insert(0, "/home/user/work")
import h2
P = sys.argv[1]
ns = h2.load_script(open(P + "script.py").read()); cds = h2.cands(h2.parse(open(P + "prompts.txt").read()))
def ev(): return h2.scores(h2.run(ns, cds))
(a0, pa0), (b0, pb0), (s0, p0) = ev(); H = ["hazelnut_crack", "hazelnut_cut", "hazelnut_hole"]
print(f"off: train={a0:.4f} rot={b0:.4f} pooled={s0:.4f} " + " ".join(f"{c[9:]}={p0[c]['f1']:.2f}" for c in H), flush=True)
for classes in (("hazelnut_crack",), ("hazelnut_cut",), ("hazelnut_hole",), tuple(H)):
    for cm in (0.3, 0.5, 0.7):
        ns["CAP_CLASSES"] = classes; ns["CAP_MAX"] = cm
        (a, pa), (b, pb), (sp, pp) = ev()
        print(f"{'+'.join(c[9:] for c in classes):16s} max {cm}: train={a:.4f} rot={b:.4f} pooled={sp:.4f} " + " ".join(f"{c[9:]}={pp[c]['f1']:.2f}(fp {pp[c]['fp']})" for c in H), flush=True)

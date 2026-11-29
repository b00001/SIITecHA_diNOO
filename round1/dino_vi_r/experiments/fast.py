"""Harness-only speed-up: after h2.load_script, swap the script's per-picture `cached` for one keyed by picture
fingerprint that lives across runs (lives here in the harness, never in the submitted script). Results are identical
(checked by fast_check). Import this module before measure/cv/search code: it patches h2.load_script."""
import sys
sys.path.insert(0, "/home/user/siteckm/round1/tools")
import h2
_STORE = {}
_orig = h2.load_script


def load_script(src):
    ns = _orig(src)
    def cached(fn, image, *params):
        key = (fn.__name__, params, image.shape, hash(image[::37, ::37].tobytes()))
        if key not in _STORE:
            _STORE[key] = fn(image, *params)
        return _STORE[key]
    ns["cached"] = cached
    return ns


h2.load_script = load_script

if __name__ == "__main__":                       # fast_check: same answers with and without the swap
    P = sys.argv[1].rstrip("/") + "/"
    src = open(P + "script.py").read(); cds = h2.cands(h2.parse(open(P + "prompts.txt").read()))
    a = h2.run(_orig(src), cds); b = h2.run(load_script(src), cds)
    same = sum(x == y for sa, sb in zip(a, b) for x, y in zip(sa, sb))
    print(f"identical answers: {same}/{sum(len(s) for s in a)}")
    (s0, _), (s1, _), (sp, _) = h2.scores(a); print(f"train {s0:.4f} rot {s1:.4f} pooled {sp:.4f}")

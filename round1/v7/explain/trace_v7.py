"""Pass 2: run the walkthrough's script.py (now DINO-VI) on the sample pictures under sys.settrace and record, for every function,
one call per picture: each executed line, the local variables that changed (arrays as thumbnails),
the helper functions called on that line, and the return value.  Output: trace.json for the web page.

Long loops are shortened: the first 3 passes and the last pass of each loop are kept, plus any pass
that runs a rare line (a line run <= 3 times in that call, e.g. `kept.append(d)`); the rest become a
"skipped" marker whose variable changes are folded into the next kept step.
"""
import sys, ast, json, pickle, hashlib, base64, collections, os, pathlib
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from walk_config import C, encode, put, INLINE, save_inline

V7 = str(C["script"]) + "/"        # the script the page walks through (WALK=vii: dino_vii, WALK=viii: dino_viii)
WORK = os.environ.get("SIITEC_WORK", "/home/user/work")
OUT = sys.argv[1] if len(sys.argv) > 1 else str(C["trace_data"])
FN = "script.py"
SRC = open(V7 + "script.py", encoding="utf-8").read()
LINES = SRC.splitlines()
SAMPLES = pickle.load(open(f"{WORK}/{C['pkl']}", "rb"))   # from samples_dino7.py
ORDER = list(SAMPLES)              # samples_dino7.py keeps the page's order and appends new rules

# ---------------------------------------------------------------- source structure
from linemap import func_keys
tree = ast.parse(SRC)
FUNCS, LOOPS = func_keys(SRC), collections.defaultdict(list)   # key: name, or '<parent>.<name>' for a repeated name
KEY_AT = {a: k for k, (a, b) in FUNCS.items()}                 # def line → key (a code object's co_firstlineno)
for node in ast.walk(tree):
    if isinstance(node, ast.FunctionDef):
        for sub in ast.walk(node):
            if isinstance(sub, (ast.For, ast.While)) and sub is not node:
                LOOPS[KEY_AT[node.lineno]].append((sub.lineno, sub.end_lineno))
# a nested def's loops belong to it, not to its parent
for name, (a, b) in FUNCS.items():
    LOOPS[name] = [lp for lp in LOOPS[name]
                   if not any(o != name and a < FUNCS[o][0] and FUNCS[o][0] <= lp[0] <= FUNCS[o][1] for o in FUNCS)]

# ---------------------------------------------------------------- value summaries
THUMBS = {}
THUMB_ARR = {}                     # files=True: key → (BGR or gray array, 'jpg' / 'png')

def thumb(a):
    a = np.asarray(a)
    if a.dtype == bool:
        v = a.astype(np.uint8) * 255; kind = "png"
    elif a.ndim == 3 and a.shape[2] == 3 and a.dtype == np.uint8:
        v = a; kind = "jpg"
    elif a.ndim == 3 and a.shape[2] == 3 and a.dtype == np.int16:
        v = np.clip(a, 0, 255).astype(np.uint8); kind = "jpg"
    else:
        x = a[..., 0] if a.ndim == 3 else a
        x = np.nan_to_num(x.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        lo = float(x.min()); hi = float(np.percentile(x, 99.5))
        if hi <= lo:
            hi = lo + 1
        u = (np.clip((x - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
        uniq = np.unique(u[::4, ::4])
        if a.dtype == np.uint8 and len(uniq) <= 2:
            v = u; kind = "png"
        else:
            v = cv2.cvtColor(cv2.applyColorMap(u, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB); kind = "jpg"
    h, w = v.shape[:2]
    s = C["thumb_side"] / max(h, w)
    if s < 1:
        v = cv2.resize(v, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    elif s > 1:
        f = int(s)
        v = cv2.resize(v, (w * f, h * f), interpolation=cv2.INTER_NEAREST)
    if v.ndim == 3:
        v = cv2.cvtColor(v, cv2.COLOR_RGB2BGR)
    b, data_uri = encode(v, "png" if kind == "png" else C["thumb_fmt"], C["thumb_q"])
    k = hashlib.md5(b).hexdigest()[:12]
    if k not in THUMBS:
        THUMBS[k] = data_uri
        if C["files"]:                          # placed on a per-sample sprite sheet at the end (sprite_sheets)
            THUMB_ARR[k] = (v, kind)
    return k

def rnd(x):
    x = float(x)
    return round(x, 4) if np.isfinite(x) else None

def is_det(x):
    return isinstance(x, dict) and "box" in x and "label" in x

def det(x):
    return {"label": x["label"], "score": rnd(x.get("score", 0)), "box": [rnd(v) for v in x["box"]]}

def is_box(x):
    return isinstance(x, (list, tuple)) and len(x) == 4 and all(isinstance(v, (int, float, np.integer, np.floating)) for v in x)

def short(r, n=160):
    r = " ".join(r.split())
    return r if len(r) <= n else r[:n - 1] + "…"

def summary(name, v):
    if callable(v) and hasattr(v, "__name__"):
        return {"r": f"<function {v.__name__}>"}
    if isinstance(v, np.ndarray):
        info = {"t": "arr", "shape": list(v.shape), "dtype": str(v.dtype)}
        if v.size and v.dtype != object:
            vv = v.astype(np.float64); fin = np.isfinite(vv)
            if fin.any():
                info.update(min=rnd(vv[fin].min()), max=rnd(vv[fin].max()), mean=rnd(vv[fin].mean()))
            if not fin.all():
                info["nonfinite"] = int((~fin).sum())
        if v.ndim >= 2 and min(v.shape[:2]) >= 16 and v.dtype != object:
            info["img"] = thumb(v)
        else:
            info["r"] = short(np.array2string(v, precision=3, threshold=12, separator=", "))
        return info
    if is_det(v):
        return {"t": "det", **det(v)}
    if isinstance(v, (list, tuple)) and v and all(is_det(x) for x in v):
        return {"t": "dets", "n": len(v), "items": [det(x) for x in v[:150]]}
    if isinstance(v, dict) and v and all(isinstance(x, list) and all(is_det(y) for y in x) for x in v.values()):
        return {"t": "byclass", "items": {k: [det(y) for y in x] for k, x in v.items()}}
    if isinstance(v, (list, tuple)) and v and all(is_box(x) for x in v):
        return {"t": "boxes", "items": [[rnd(c) for c in x] for x in v[:60]]}
    if is_box(v) and name in ("box", "b", "cb", "bx", "a", "box_"):
        return {"t": "box", "v": [rnd(c) for c in v]}
    if isinstance(v, (float, np.floating)):
        return {"r": repr(rnd(v))}
    if isinstance(v, (int, np.integer, bool, np.bool_, str)) or v is None:
        return {"r": repr(v.item() if hasattr(v, "item") else v)}
    if isinstance(v, (list, tuple, set, dict)):
        return {"r": short(repr(v)), "n": len(v)}
    if hasattr(v, "co_code"):
        return {"r": f"<code {v.co_name}>"}
    return {"r": short(repr(v))}

def sig(v):
    if isinstance(v, np.ndarray):
        st = max(1, int(np.prod(v.shape[:2]) ** 0.5 // 48)) if v.ndim >= 2 else 1
        sub = v[::st, ::st] if v.ndim >= 2 else v[:256]
        return ("a", id(v), v.shape, str(v.dtype), hashlib.md5(np.ascontiguousarray(sub).tobytes()).hexdigest())
    if isinstance(v, dict):
        return ("d", id(v), len(v), tuple((k, len(x) if isinstance(x, list) else repr(x)[:40]) for k, x in list(v.items())[:40]))
    if isinstance(v, (list, tuple)):
        return ("l", id(v), len(v), repr(v[-1])[:60] if v else "")
    try:
        return ("v", repr(v)[:200])
    except Exception:
        return ("o", id(v))

# ---------------------------------------------------------------- tracer
REC, COUNT, ACTIVE = {}, collections.Counter(), {}
cur = {"sample": None}

class Call:
    def __init__(self, name, frame):
        self.name, self.steps, self.sigs = name, [], {}
        self.add("call", frame.f_code.co_firstlineno, frame)

    def vars(self, frame):
        ch = {}
        for k, v in list(frame.f_locals.items()):
            if k.startswith("__"):
                continue
            s = sig(v)
            if self.sigs.get(k) != s:
                self.sigs[k] = s
                ch[k] = summary(k, v)
        return ch

    def add(self, ev, line, frame, ret=None):
        prev = self.steps[-1] if self.steps else None
        if ev == "line" and prev and prev["ev"] == "line" and prev["line"] == line:
            prev["rep"] = prev.get("rep", 1) + 1          # a comprehension runs its line once per item
            prev["vars"].update(self.vars(frame))
            return
        st = {"ev": ev, "line": line, "vars": self.vars(frame), "calls": {}}
        if ev == "return":
            st["ret"] = summary("return", ret)
        self.steps.append(st)

    def local(self, frame, event, arg):
        if event == "line":
            self.add("line", frame.f_lineno, frame)
        elif event == "return":
            self.add("return", frame.f_lineno, frame, arg)
            ACTIVE.pop(id(frame), None)
        return self.local

def gtrace(frame, event, arg):
    if event != "call" or frame.f_code.co_filename != FN:
        return None
    if frame.f_code.co_name.startswith("<"):
        return None
    name = KEY_AT.get(frame.f_code.co_firstlineno, frame.f_code.co_name)
    p = frame.f_back
    while p is not None and p.f_code.co_filename == FN and p.f_code.co_name.startswith("<"):
        p = p.f_back
    if p is not None and id(p) in ACTIVE:
        c = ACTIVE[id(p)].steps[-1]["calls"]
        c[name] = c.get(name, 0) + 1
    key = (name, cur["sample"])
    COUNT[key] += 1
    if key in REC:
        return None
    rec = Call(name, frame)
    REC[key] = rec
    ACTIVE[id(frame)] = rec
    return rec.local

# ---------------------------------------------------------------- loop shortening
def shorten(name, steps, cap=700):
    n = len(steps); keep = [True] * n
    hits = collections.Counter(s["line"] for s in steps)
    rare = {l for l, c in hits.items() if c <= 3}
    for ls, le in sorted(LOOPS.get(name, []), key=lambda x: (x[0], -x[1])):
        i = 0
        while i < n:
            if keep[i] and steps[i]["line"] == ls and steps[i]["ev"] == "line":
                j, idx = i, []
                while j < n and steps[j]["ev"] == "line" and ls <= steps[j]["line"] <= le:
                    idx.append(j); j += 1
                its, curit = [], []
                for k in idx:
                    if steps[k]["line"] == ls and curit:
                        its.append(curit); curit = []
                    curit.append(k)
                if curit:
                    its.append(curit)
                for t, it in enumerate(its):
                    if t < 3 or t == len(its) - 1 or any(steps[k]["line"] in rare for k in it):
                        continue
                    for k in it:
                        keep[k] = False
                i = max(j, i + 1)
            else:
                i += 1
    out, pend_vars, pend_calls, skipped = [], {}, {}, 0
    for k, s in enumerate(steps):
        if not keep[k]:
            skipped += 1
            pend_vars.update(s["vars"])
            for c, m in s["calls"].items():
                pend_calls[c] = pend_calls.get(c, 0) + m
            continue
        s = dict(s)
        if skipped:
            s["skip"] = skipped
            s["skipCalls"] = pend_calls
            s["vars"] = {**pend_vars, **s["vars"]}
            pend_vars, pend_calls, skipped = {}, {}, 0
        out.append(s)
    if len(out) > cap:
        out = out[:cap - 1] + [dict(out[-1], cut=len(out) - cap + 1)]
    return out

# ---------------------------------------------------------------- run
cv2.__dict__.pop("_siitec_team_cache", None)
code = compile(SRC, FN, "exec")
ns = {"np": np, "cv2": cv2}
exec(code, ns)
samples = {}
for key in ORDER:
    smp = SAMPLES[key]
    img = cv2.cvtColor(cv2.imread(f"{WORK}/{smp.get('set', 'siitec_round1_train')}/images/{smp['file']}"), cv2.COLOR_BGR2RGB)
    dets = [dict(d, box=list(d["box"])) for d in smp["cands"]]
    cur["sample"] = key
    sys.settrace(gtrace)
    out = ns["my_filter"](img, dets)
    drawn = ns["my_draw"](img, out, smp["answers"])
    sys.settrace(None)
    H, W = img.shape[:2]
    s = min(1.0, C["img_side"] / max(H, W)) if C["files"] else C["img_side"] / max(H, W)   # never enlarged past the file
    small = cv2.resize(img, (int(W * s), int(H * s)), interpolation=cv2.INTER_AREA)
    small_uri = put(cv2.cvtColor(small, cv2.COLOR_RGB2BGR), C["img_fmt"], C["img_q"])
    samples[key] = {"file": smp["file"], "set": smp.get("set", "siitec_round1_train"), "fp16": bool(smp.get("fp16")), "category": smp["cat"], "gt": [det({**g, "score": 1}) for g in smp["answers"]],
                    "W": W, "H": H, "img": small_uri,
                    "out": [det(o) for o in out], "cands": [det(d) for d in dets], "drawn": thumb(drawn)}
    print(key, smp["file"], "->", [(o["label"], round(o["score"], 3)) for o in out], flush=True)

def after_line(steps):
    """A line event fires before its line runs. Give each line step the changes its line made
    (the next event's changes), so the page shows the state right after the highlighted line."""
    out = [dict(s) for s in steps]
    for k in range(1, len(out)):
        if out[k]["ev"] == "line":
            out[k]["vars"] = steps[k + 1]["vars"] if k + 1 < len(steps) else {}
    for k in range(1, len(out)):
        if out[k]["ev"] == "return":
            out[k]["vars"] = {}
    return out

calls = collections.defaultdict(dict)
for (name, smp), rec in REC.items():
    st = shorten(name, after_line(rec.steps))
    calls[name][smp] = {"steps": st, "count": COUNT[(name, smp)], "raw": len(rec.steps)}
funcs = {name: {"start": a, "end": b, "src": LINES[a - 1:b]} for name, (a, b) in FUNCS.items()}


def sprite_sheets():
    """files=True: the thumbnails each sample uses go on that sample's sheet (one JPEG and one PNG for masks; a thumbnail
    used by several samples goes on the first one's sheet), so the artifact needs ~2 files per sample instead of one per
    thumbnail. THUMBS[k] becomes {s: sheet file, x, y, w, h, sw}; the one-file page gets each thumbnail on its own."""
    owner = {}

    def walk(o, smp):
        if isinstance(o, dict):
            k = o.get("img")
            if isinstance(k, str) and k in THUMB_ARR:
                owner.setdefault(k, smp)
            for v in o.values():
                walk(v, smp)
        elif isinstance(o, list):
            for v in o:
                walk(v, smp)

    for smp in ORDER:
        owner.setdefault(samples[smp]["drawn"], smp)
        for per in calls.values():
            if smp in per:
                walk(per[smp], smp)
    out, gap, width = {}, 2, 4 * C["thumb_side"] + 3 * 2
    for smp in ORDER:
        for kind in ("jpg", "png"):
            keys = sorted((k for k, o in owner.items() if o == smp and THUMB_ARR[k][1] == kind),
                          key=lambda k: (-THUMB_ARR[k][0].shape[0], k))
            if not keys:
                continue
            x = y = row_h = 0
            place = {}
            for k in keys:
                h, w = THUMB_ARR[k][0].shape[:2]
                if x and x + w > width:
                    x, y, row_h = 0, y + row_h + gap, 0
                place[k] = (x, y)
                x, row_h = x + w + gap, max(row_h, h)
            sheet = np.zeros((y + row_h, width) + (() if kind == "png" else (3,)), np.uint8)
            for k, (px, py) in place.items():
                a = THUMB_ARR[k][0]
                sheet[py:py + a.shape[0], px:px + a.shape[1]] = a
            path = put(sheet, "png" if kind == "png" else C["thumb_fmt"], C["thumb_q"])
            INLINE.pop(path, None)                   # the one-file page takes each thumbnail on its own instead
            for k, (px, py) in place.items():
                a = THUMB_ARR[k][0]
                out[k] = {"s": path, "x": px, "y": py, "w": a.shape[1], "h": a.shape[0], "sw": width}
                INLINE["thumb:" + k] = encode(a, "png" if kind == "png" else C["thumb_fmt"], C["q_inline"])[1]
    return out


if C["files"]:
    THUMBS = sprite_sheets()
    save_inline("trace")
    print("sprite sheets:", len({t["s"] for t in THUMBS.values()}), "for", len(THUMBS), "thumbnails")
json.dump({"samples": samples, "order": ORDER, "funcs": funcs, "calls": calls, "thumbs": THUMBS},
          open(OUT, "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"), allow_nan=False)
print("functions traced:", len(calls), "of", len(FUNCS), "| missing:", sorted(set(FUNCS) - set(calls)))
print("steps kept:", sum(len(c["steps"]) for f in calls.values() for c in f.values()),
      "raw:", sum(c["raw"] for f in calls.values() for c in f.values()), "| thumbs:", len(THUMBS))

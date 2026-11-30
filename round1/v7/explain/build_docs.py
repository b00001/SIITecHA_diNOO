"""Write the walkthrough page for WALK (walk_config.py) and copy it into its docs folder as a standalone site.
The page is the template page/index.html (the Artifact version: no <head>, the Artifact host adds it) with the name,
script folder and counts filled in from that walkthrough's trace.json / transforms.json. WALK=vii leaves the DINO-VII
page text as it is (only its docs copy is rewritten); WALK=viii writes page_viii/index.html and docs/dino_viii/.
The docs copy gets its own <head>."""
import json, re, shutil
from walk_config import C, HERE, WALK

page = (HERE / "page" / "index.html").read_text(encoding="utf-8")
if WALK != "vii":
    D = json.load(open(C["page"] / "trace.json", encoding="utf-8"))
    T = json.load(open(C["page"] / "transforms.json", encoding="utf-8"))
    nf, ns, nt = len(D["funcs"]), len(D["samples"]), len(T["items"])
    nrot = sum(s.get("set") == "siitec_round1_rot" for s in D["samples"].values())
    pics = f"ชุดฝึก {ns} ภาพ" + (f" ({nrot} ภาพจากชุดหมุน)" if nrot else "")
    subs = [(r"<title>[^<]*</title>", f"<title>เดินโค้ด {C['name']}</title>", 1),
            (r'(<div class="eyebrow">)round1 / [^<]*(</div>)',
             rf"\1round1 / {C['script'].name} / script.py{C['tag']} · {nf} ฟังก์ชัน · ตัวล่าสุด · ทุกกรอบเป็นกรอบของ OWLv2\2", 1),
            (r"<h1>เดินโค้ด [^<]* ทีละบรรทัด</h1>", f"<h1>เดินโค้ด {C['name']} ทีละบรรทัด</h1>", 1),
            (r"ชุดฝึก \d+ ภาพ( \([^)]*\))?", pics, 2),
            (r'(<span class="n">)\d+ ฟังก์ชัน(</span>)', rf"\g<1>{nf} ฟังก์ชัน\2", 1),
            (r'(<span class="n" id="tfCount">)\d+ แบบ(</span>)', rf"\g<1>{nt} แบบ\2", 1),
            (r"DINO-VII(?!I)", C["name"], 3)]
    for pat, rep, n in subs:
        page, k = re.subn(pat, rep, page)
        assert k == n, (pat, k)
    C["page"].mkdir(exist_ok=True)
    (C["page"] / "index.html").write_text(page, encoding="utf-8", newline="\n")
    print(f"{C['page'].name}/index.html: {C['name']} · {nf} functions · {pics} · {nt} transforms")

DOCS = C["docs"]
DOCS.mkdir(parents=True, exist_ok=True)
cut = page.index("<style>")
meta, body = page[:cut].replace('<meta name="claude:viewport-fit-sides" content="cover">\n', ""), page[cut:]
head = """<!doctype html>
<html lang="th">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<style>
:root { padding-top: env(safe-area-inset-top, 0px); padding-bottom: env(safe-area-inset-bottom, 0px); }
html { -webkit-text-size-adjust: 100%; }
body { margin: 0; }
img { max-width: 100%; }
[hidden] { display: none !important; }
</style>
""" + meta + """</head>
<body>
"""
(DOCS / "index.html").write_text(head + body + "\n</body>\n</html>\n", encoding="utf-8")
for f in ("trace.json", "transforms.json"):
    shutil.copy(C["page"] / f, DOCS / f)
(DOCS / ".nojekyll").write_text("")
print(f"{DOCS} written:", sorted(p.name for p in DOCS.iterdir()))

if C["files"]:
    # Pictures are files (walk_config.py files=True). Three outputs:
    #  docs/<walk>/img/        the pictures the page uses, next to the docs copy (the standalone site)
    #  <page>/artifact.html    the Artifact page: step data inline and gzip packed, pictures stay img/<name> files
    #                          (publish it with the files of <page>/img/ as img/<name>)
    #  <page>/onefile.html     everything in one file: pictures inline at q_inline, step data gzip packed
    import copy, subprocess, sys
    from walk_config import load_inline
    D = json.load(open(C["page"] / "trace.json", encoding="utf-8"))
    T = json.load(open(C["page"] / "transforms.json", encoding="utf-8"))
    refs = set()

    def collect(o):
        if isinstance(o, dict):
            for v in o.values():
                collect(v)
        elif isinstance(o, list):
            for v in o:
                collect(v)
        elif isinstance(o, str) and o.startswith("img/"):
            refs.add(o)
    collect(D); collect(T)
    missing = sorted(r for r in refs if not (C["page"] / r).is_file())
    assert not missing, missing[:5]
    stale = [p for p in (C["page"] / "img").iterdir() if f"img/{p.name}" not in refs]
    for p in stale:                                  # left by an earlier build
        p.unlink()
    shutil.rmtree(DOCS / "img", ignore_errors=True)
    (DOCS / "img").mkdir()
    for r in sorted(refs):
        shutil.copy(C["page"] / r, DOCS / r)
    img_mb = sum((C["page"] / r).stat().st_size for r in refs) / 1e6
    print(f"pictures: {len(refs)} files · {img_mb:.2f} MB · removed {len(stale)} stale")

    tools = HERE.parents[1] / "tools"
    def one_page(folder, out):
        subprocess.run([sys.executable, str(tools / "inline_page.py"), str(folder), str(out)], check=True)
        subprocess.run([sys.executable, str(tools / "gzip_inline.py"), str(out), str(out)], check=True)
    one_page(C["page"], C["page"] / "artifact.html")

    INL = load_inline()
    def inline(o):
        if isinstance(o, dict):
            return {k: inline(v) for k, v in o.items()}
        if isinstance(o, list):
            return [inline(v) for v in o]
        if isinstance(o, str) and o.startswith("img/"):
            return INL[o]
        return o
    D1 = copy.deepcopy(D)                            # sprite cells become their own inline pictures (sheets are not inlined)
    D1["thumbs"] = {k: INL["thumb:" + k] if isinstance(v, dict) else v for k, v in D1["thumbs"].items()}
    D1, T1 = inline(D1), inline(copy.deepcopy(T))
    tmp = C["page"] / "_onefile"
    shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir()
    shutil.copy(C["page"] / "index.html", tmp / "index.html")
    for name, obj in (("trace.json", D1), ("transforms.json", T1)):
        json.dump(obj, open(tmp / name, "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
    one = C["page"] / "onefile.html"
    one_page(tmp, one)
    shutil.rmtree(tmp)
    one.write_text('<meta charset="utf-8">\n' + one.read_text(encoding="utf-8"), encoding="utf-8", newline="")  # opens from disk too
    left = [s for s in json.dumps([D1, T1]).split('"') if s.startswith("img/")]
    assert not left, left[:3]
    for p in (C["page"] / "artifact.html", one):
        print(f"{p}: {p.stat().st_size / 1e6:.2f} MB")
    assert one.stat().st_size < 16e6

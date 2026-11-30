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

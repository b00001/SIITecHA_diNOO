"""Copy the walkthrough page into docs/ as a standalone site for GitHub Pages.
The Artifact version (page/index.html) has no <head>; the Artifact host adds it. Here we add it ourselves."""
import shutil, pathlib
HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DOCS = ROOT / "docs"
DOCS.mkdir(exist_ok=True)
page = (HERE / "page" / "index.html").read_text()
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
(DOCS / "index.html").write_text(head + body + "\n</body>\n</html>\n")
for f in ("trace.json", "transforms.json"):
    shutil.copy(HERE / "page" / f, DOCS / f)
(DOCS / ".nojekyll").write_text("")
print("docs/ written:", sorted(p.name for p in DOCS.iterdir()))

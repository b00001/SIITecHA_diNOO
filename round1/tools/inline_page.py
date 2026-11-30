"""Make a one-file walkthrough page: put trace.json and transforms.json inside index.html, so the page needs no
second download (the phone app failed to fetch trace.json next to the artifact page).
usage: python inline_page.py FOLDER OUT.html   (FOLDER holds index.html, trace.json, transforms.json)
The page's getJSON(url) reads <script type="application/json" id="data:URL"> first and only fetches when it is absent."""
import json, sys
from pathlib import Path

F, OUT = Path(sys.argv[1]), Path(sys.argv[2])
HOOK = "  async function getJSON(url) {\n"
INLINE = ('    const inl = document.getElementById("data:" + url);              // data inside the page: no download\n'
          '    if (inl) return JSON.parse(inl.textContent);\n')
page = (F / "index.html").read_text(encoding="utf-8")
assert page.count(HOOK) == 1, "getJSON not found"
if INLINE not in page:
    page = page.replace(HOOK, HOOK + INLINE)
blocks = []
for name in ("trace.json", "transforms.json"):
    text = json.dumps(json.loads((F / name).read_text(encoding="utf-8")), ensure_ascii=False, separators=(",", ":"))
    blocks.append(f'<script type="application/json" id="data:{name}">{text.replace("</", "<\\/")}</script>\n')
i = page.index("<script>")                       # data blocks go before the page script that reads them
page = page[:i] + "".join(blocks) + page[i:]
OUT.write_text(page, encoding="utf-8", newline="")
print(f"wrote {OUT}: {OUT.stat().st_size / 1e6:.2f} MB")

"""Shrink a one-file walkthrough page: gzip each inline <script type="application/json" id="data:NAME"> block and store
it as base64; the page's getJSON unpacks it with the browser's DecompressionStream. usage: python gzip_inline.py IN.html OUT.html"""
import base64, gzip, re, sys

src, dst = sys.argv[1], sys.argv[2]
page = open(src, encoding="utf-8").read()
HOOK = '    const inl = document.getElementById("data:" + url);              // data inside the page: no download\n' \
       '    if (inl) return JSON.parse(inl.textContent);\n'
NEW = ('    const inl = document.getElementById("data:" + url);              // data inside the page: no download\n'
       '    if (inl && inl.dataset.enc === "gzip-b64") {                      // packed by gzip_inline.py\n'
       '      const bin = Uint8Array.from(atob(inl.textContent.trim()), (c) => c.charCodeAt(0));\n'
       '      return JSON.parse(await new Response(new Blob([bin]).stream().pipeThrough(new DecompressionStream("gzip"))).text());\n'
       '    }\n'
       '    if (inl) return JSON.parse(inl.textContent);\n')
assert page.count(HOOK) == 1, "inline getJSON hook not found"
page = page.replace(HOOK, NEW)


def pack(m):
    raw = m.group(2).replace("<\\/", "</").encode("utf-8")
    return f'<script type="application/json" id="data:{m.group(1)}" data-enc="gzip-b64">' \
           f'{base64.b64encode(gzip.compress(raw, 9)).decode()}</script>'


page, n = re.subn(r'<script type="application/json" id="data:([^"]+)">(.*?)</script>', pack, page, flags=re.S)
open(dst, "w", encoding="utf-8", newline="").write(page)
print(f"wrote {dst}: {len(page.encode()) / 1e6:.2f} MB, packed {n} data blocks")

"""รายงานภาพที่ผิด (ทักผิด) และภาพที่พลาด (หาไม่เจอ) เป็นไฟล์ HTML ไฟล์เดียว เปิดใน VS Code หรือเบราว์เซอร์ได้เลย
รัน my_filter ของโฟลเดอร์นั้นจริงกับกรอบ OWLv2 ที่เก็บไว้ (ไม่ต้องโหลด cache 2.6 GB) ภาพชุดฝึกกับชุดหมุนวางคู่กัน
  เขียว = เฉลยที่เจอ · เหลือง = เฉลยที่พลาด · แดง = ทักผิด · ม่วงเส้นประ = กรอบ OWLv2 ที่ตรงเฉลยที่พลาดมากสุด (พร้อมคะแนน)
usage: python error_report.py FOLDER [OUT.html] [CANDS.json]
  CANDS ตั้งต้น = $SIITEC_WORK/analysis/dino_vii_cands.json (สร้างด้วย tools/errors.py ถ้าเปลี่ยน prompts.txt ต้องสร้างใหม่)"""
import base64, html, json, os, re, sys
from pathlib import Path
import cv2, numpy as np

W = Path(os.environ.get("SIITEC_WORK", "/c/Users/zcban/siitec-work"))
sys.path.insert(0, os.environ.get("SIITEC_ORG", "/c/Users/zcban/siitec-org"))
import siitec_owl as so

FOLDER = Path(sys.argv[1])
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else W / "analysis" / f"report_{FOLDER.name}.html"
CANDS = Path(sys.argv[3]) if len(sys.argv) > 3 else W / "analysis" / "dino_vii_cands.json"
SETS = (("siitec_round1_train", "ชุดฝึก"), ("siitec_round1_rot", "ชุดหมุน/กลับด้าน"))
GREEN, YELLOW, RED, MAGENTA = (40, 200, 60), (255, 215, 0), (235, 40, 40), (220, 60, 255)
SIDE = 420

ns = {"np": np, "cv2": cv2}
exec(open(FOLDER / "script.py", encoding="utf-8").read(), ns)
cands = json.load(open(CANDS))
CLASSES = json.load(open(W / SETS[0][0] / "labels.json"))["classes"]
THR = ns.get("THRESHOLD", {})


def dashed(img, b, color, t=2, dash=10):
    x1, y1, x2, y2 = [int(v) for v in b]
    for (a, c) in (((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)), ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))):
        n = max(1, int(np.hypot(c[0] - a[0], c[1] - a[1]) // dash))
        for i in range(0, n, 2):
            p = (int(a[0] + (c[0] - a[0]) * i / n), int(a[1] + (c[1] - a[1]) * i / n))
            q = (int(a[0] + (c[0] - a[0]) * min(i + 1, n) / n), int(a[1] + (c[1] - a[1]) * min(i + 1, n) / n))
            cv2.line(img, p, q, color, t)


def tag(img, b, text, color):
    x, y = int(b[0]), max(14, int(b[1]) - 4)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)


def short(c):
    return c.split("_", 1)[1] if c.count("_") > 1 else c


def analyse(st, r):
    """ผลของภาพหนึ่ง: (ภาพที่วาดแล้ว, รายการข้อผิดพลาดเป็นข้อความ, มีผิดไหม)"""
    img = cv2.cvtColor(cv2.imread(str(W / st / "images" / r["file"])), cv2.COLOR_BGR2RGB)
    ds = cands[st].get(r["file"], [])
    out = ns["my_filter"](img, [dict(d, box=list(d["box"])) for d in ds])
    s = SIDE / max(img.shape[:2])
    canvas = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    sc = lambda b: [v * s for v in b]
    notes, bad = [], False
    for c in CLASSES:
        fc = [d for d in out if d["label"] == c]
        gc = [g for g in r["boxes"] if g["label"] == c]
        if not fc and not gc:
            continue
        fh, ah = so.match(fc, gc)
        same = sorted([d for d in ds if d["label"] == c], key=lambda d: -d["score"])
        for g, hit in zip(gc, ah):
            if hit:
                cv2.rectangle(canvas, *[tuple(int(v) for v in p) for p in (sc(g["box"])[:2], sc(g["box"])[2:])], GREEN, 2)
                continue
            bad = True
            b = sc(g["box"])
            cv2.rectangle(canvas, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), YELLOW, 3)
            tag(canvas, b, "MISS " + short(c), YELLOW)
            cand = max(((k + 1, d, so._iou(d["box"], g["box"])) for k, d in enumerate(same)), key=lambda t: t[2], default=None)
            other = max(((d, so._iou(d["box"], g["box"])) for d in ds if d["label"] != c), key=lambda t: t[1], default=None)
            txt = f"<b class=miss>พลาด</b> {c}: "
            if cand and cand[2] >= 0.3:
                dashed(canvas, sc(cand[1]["box"]), MAGENTA)
                tag(canvas, [sc(cand[1]["box"])[0], sc(cand[1]["box"])[3] + 16], f"#{cand[0]} {cand[1]['score']:.3f}", MAGENTA)
                txt += (f"OWLv2 มีกรอบแบบเดียวกันตรงเฉลย อันดับ #{cand[0]} คะแนน {cand[1]['score']:.3f} "
                        f"(IoU {cand[2]:.2f}) · เกณฑ์ {THR.get(c, '-')}")
            elif other and other[1] >= 0.3:
                dashed(canvas, sc(other[0]["box"]), MAGENTA)
                txt += (f"ไม่มีกรอบแบบเดียวกันตรงเฉลย แต่กรอบ {other[0]['label']} คะแนน {other[0]['score']:.3f} "
                        f"ทับเฉลย (IoU {other[1]:.2f})")
            else:
                txt += "ไม่มีกรอบ OWLv2 ใดทับเฉลยถึง IoU 0.3"
            notes.append(txt)
        for d, hit in zip(fc, fh):
            if hit:
                continue
            bad = True
            b = sc(d["box"])
            cv2.rectangle(canvas, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), RED, 3)
            tag(canvas, b, f"FA {short(c)} {d['score']:.3f}", RED)
            ov = max(((so._iou(d["box"], g["box"]), g["label"]) for g in r["boxes"]), default=(0.0, "good"))
            where = ("ภาพปกติ" if not r["boxes"] else
                     f"ตรงจุดเสียแต่ผิดแบบ (เฉลยคือ {ov[1]}, IoU {ov[0]:.2f})" if ov[0] >= 0.3 else "ผิดที่")
            notes.append(f"<b class=fa>ทักผิด</b> {c} คะแนน {d['score']:.3f} · {where}")
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 82])
    return base64.b64encode(buf).decode(), notes, bad, out


def main():
    recs = {st: json.load(open(W / st / "labels.json"))["images"] for st, _ in SETS}
    rows, founds = {}, {st: [] for st, _ in SETS}
    for st, _ in SETS:
        for r in recs[st]:
            img, notes, bad, out = analyse(st, r)
            founds[st].append(out)
            rows.setdefault(r["file"], {"truth": sorted({g["label"] for g in r["boxes"]}) or ["good"],
                                        "cat": r["category"]})[st] = (img, notes, bad)
            print(st[14:], r["file"], "error" if bad else "", flush=True)
    scores = {st: so.evaluate(recs[st], founds[st], CLASSES) for st, _ in SETS}

    head = "".join(f"<th>{name}</th>" for _, name in SETS)
    table = "".join(
        f"<tr><td>{c}</td>" + "".join(
            f"<td>{scores[st][1][c]['f1']:.3f} <small>(เจอ {scores[st][1][c]['tp']} · ทักผิด {scores[st][1][c]['fp']}"
            f" · พลาด {scores[st][1][c]['fn']})</small></td>" for st, _ in SETS) + "</tr>" for c in CLASSES)
    total = "".join(f"<td><b>{scores[st][0]:.4f}</b></td>" for st, _ in SETS)

    groups = {}
    for f, v in sorted(rows.items()):
        if any(v.get(st, (0, 0, False))[2] for st, _ in SETS):
            groups.setdefault(v["cat"], []).append((f, v))
    body = []
    for cat in sorted(groups):
        body.append(f"<h2>{cat} · {len(groups[cat])} ภาพ</h2>")
        for f, v in groups[cat]:
            cells = []
            for st, name in SETS:
                img, notes, bad = v[st]
                plain = json.dumps([re.sub("<[^>]+>", "", n) for n in notes], ensure_ascii=False)
                cells.append(f"<div class=cell><div class=cap>{name}{' · <b class=fa>ผิด</b>' if bad else ' · ถูกหมด'}</div>"
                             f"<img src='data:image/jpeg;base64,{img}'><ul>"
                             + "".join(f"<li>{n}</li>" for n in notes) + "</ul>"
                             f"<textarea class=note placeholder='คอมเมนต์ภาพนี้ ({name})' data-file='{html.escape(f)}' "
                             f"data-set='{'train' if st.endswith('train') else 'rot'}' "
                             f"data-truth='{html.escape(json.dumps(v['truth']))}' data-errors='{html.escape(plain)}'></textarea></div>")
            body.append(f"<div class=pic><h3>{html.escape(f)} <small>เฉลย: {', '.join(v['truth'])}</small></h3>"
                        f"<div class=pair>{''.join(cells)}</div></div>")
    n_err = sum(len(g) for g in groups.values())
    OUT.write_text(f"""<!doctype html><html lang=th><meta charset=utf-8>
<title>ภาพที่ผิดและพลาด · {FOLDER.name}</title>
<style>
body{{font-family:'Segoe UI',Tahoma,sans-serif;margin:16px;background:#14161a;color:#e8e8e8}}
h2{{border-bottom:1px solid #444;padding-bottom:4px;margin-top:32px}} h3{{margin:6px 0}} small{{color:#aaa;font-weight:normal}}
table{{border-collapse:collapse}} td,th{{border:1px solid #333;padding:4px 10px;text-align:left}}
.pic{{background:#1d2026;border-radius:8px;padding:10px;margin:12px 0}} .pair{{display:flex;flex-wrap:wrap;gap:14px}}
.cell{{flex:1 1 {SIDE}px;max-width:{SIDE + 20}px}} .cell img{{width:100%;border-radius:4px}} .cap{{font-size:13px;color:#bbb;margin-bottom:4px}}
ul{{font-size:13px;padding-left:18px;margin:6px 0}}
textarea.note{{width:100%;box-sizing:border-box;min-height:54px;background:#101215;color:#eee;border:1px solid #444;border-radius:4px;
  padding:6px;font:13px 'Segoe UI',Tahoma,sans-serif;resize:vertical}} textarea.note:not(:placeholder-shown){{border-color:#4a8cff}}
.bar{{position:sticky;top:0;z-index:5;background:#14161ae8;padding:8px 0;display:flex;gap:8px;flex-wrap:wrap;align-items:center}}
.bar button,.bar label{{background:#2b62d9;color:#fff;border:0;border-radius:4px;padding:6px 12px;font-size:14px;cursor:pointer}}
.bar label{{background:#3a3f4a}} #count{{color:#aaa;font-size:13px}} #dump{{width:100%;min-height:120px;display:none;
  background:#101215;color:#cfe;border:1px solid #444;font:12px monospace}} .miss{{color:#ffd700}} .fa{{color:#ff5a5a}}
.legend span{{display:inline-block;margin-right:14px}}
</style>
<h1>ภาพที่ผิดและพลาด · {html.escape(FOLDER.name)}</h1>
<div class=bar><button id=save>บันทึก JSON</button><button id=copy>คัดลอก JSON</button>
<label>โหลด JSON<input id=load type=file accept=.json hidden></label><span id=count></span>
<textarea id=dump readonly></textarea></div>
<p class=legend><span style=color:#28c83c>■ เฉลยที่เจอ</span><span style=color:#ffd700>■ เฉลยที่พลาด (MISS)</span>
<span style=color:#eb2828>■ ทักผิด (FA)</span><span style=color:#dc3cff>┅ กรอบ OWLv2 ที่ตรงเฉลยที่พลาดมากสุด (#อันดับ คะแนน)</span></p>
<p>ภาพที่มีข้อผิดพลาดอย่างน้อยหนึ่งชุด: {n_err} ภาพ · ทุกกรอบที่ส่งคืนเป็นกรอบของ OWLv2</p>
<table><tr><th>แบบ</th>{head}</tr>{table}<tr><td><b>รวม (เฉลี่ย F1)</b></td>{total}</tr></table>
{''.join(body)}
<script>
const VERSION = {json.dumps(FOLDER.name)}, KEY = "siitec-notes-" + VERSION;
const boxes = [...document.querySelectorAll("textarea.note")];
const id = t => t.dataset.file + "|" + t.dataset.set;
function store() {{ try {{ const o = {{}}; boxes.forEach(t => {{ if (t.value.trim()) o[id(t)] = t.value; }});
  localStorage.setItem(KEY, JSON.stringify(o)); }} catch (e) {{}} }}
function count() {{ document.getElementById("count").textContent =
  "มีคอมเมนต์ " + boxes.filter(t => t.value.trim()).length + " / " + boxes.length + " ภาพ"; }}
try {{ const o = JSON.parse(localStorage.getItem(KEY) || "{{}}"); boxes.forEach(t => {{ if (o[id(t)]) t.value = o[id(t)]; }}); }} catch (e) {{}}
boxes.forEach(t => t.addEventListener("input", () => {{ store(); count(); }})); count();
function payload() {{ return JSON.stringify({{ version: VERSION, saved: new Date().toISOString(),
  comments: boxes.filter(t => t.value.trim()).map(t => ({{ file: t.dataset.file, set: t.dataset.set,
    truth: JSON.parse(t.dataset.truth), errors: JSON.parse(t.dataset.errors), comment: t.value.trim() }})) }}, null, 2); }}
document.getElementById("save").onclick = () => {{ const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([payload()], {{ type: "application/json" }}));
  a.download = "comments_" + VERSION + ".json"; document.body.appendChild(a); a.click(); a.remove(); }};
document.getElementById("copy").onclick = async () => {{ const d = document.getElementById("dump");
  d.value = payload(); d.style.display = "block"; d.select();
  try {{ await navigator.clipboard.writeText(d.value); }} catch (e) {{ try {{ document.execCommand("copy"); }} catch (e2) {{}} }} }};
document.getElementById("load").onchange = e => {{ const f = e.target.files[0]; if (!f) return; f.text().then(txt => {{
  const o = JSON.parse(txt); const m = {{}}; (o.comments || []).forEach(c => m[c.file + "|" + c.set] = c.comment);
  boxes.forEach(t => {{ if (m[id(t)] !== undefined) t.value = m[id(t)]; }}); store(); count(); }}); }};
</script>
</html>""", encoding="utf-8")
    print("wrote", OUT, f"({OUT.stat().st_size // 1024} KB)", "·", n_err, "pictures with errors",
          "· train", round(scores[SETS[0][0]][0], 4), "rot", round(scores[SETS[1][0]][0], 4))


if __name__ == "__main__":
    main()

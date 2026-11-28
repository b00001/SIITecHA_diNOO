# =============================================================================
# เซลล์ไล่ค่าอัตโนมัติ — วางในเซลล์ใหม่ใต้เซลล์ "เริ่ม" ของ round1.ipynb แล้วกด ▶
# (ต้องกด Run ในหน้าจอหลักอย่างน้อย 1 ครั้งก่อน)
#
# แทนที่จะแก้เลขแล้วกด Run ทีละครั้ง เซลล์นี้ลองหลายค่าในครั้งเดียว แล้วพิมพ์ตารางคะแนน
# ใช้คำค้นและ script.py ที่อยู่ในหน้าจอตอนนี้ (ไม่แก้อะไรในหน้าจอ)
# =============================================================================
import numpy as np, cv2
import siitec_owl as so, siitec_ui

ds = app.train
if "_imgs" not in globals():                        # อ่านภาพครั้งเดียว ใช้ซ้ำทุกครั้งที่รันเซลล์นี้
    _imgs = [so.read_rgb(ds.dir / r["file"]) for r in ds.records]


def load():
    """script.py + prompts.txt จากหน้าจอตอนนี้ -> (namespace ของ script, กรอบที่ OWLv2 เสนอ)"""
    ns = {"np": np, "cv2": cv2}
    exec(app.script_area.value, ns)
    prompts, errors = siitec_ui.parse_prompts(app.prompt_area.value, ds.classes)
    assert not errors, errors
    return ns, app.finder.find(ds.cache, ds.records, prompts)


def evaluate(ns, cands):
    found = [so.check_detections(ns["my_filter"](im, [dict(d, box=list(d["box"])) for d in ds_]), r["file"])
             for im, r, ds_ in zip(_imgs, ds.records, cands)]
    s, per, _ = so.evaluate(ds.records, found, ds.classes)
    return s, per


def sweep_threshold(cls, values):
    """ลองเกณฑ์หลายค่าของแบบเดียว"""
    ns, cands = load()
    old = ns["THRESHOLD"][cls]
    print(f"{cls}  (ค่าปัจจุบัน {old})")
    print(" เกณฑ์    รวม     F1แบบนี้  ถูก ทักผิด พลาด")
    for t in values:
        ns["THRESHOLD"][cls] = t
        s, per = evaluate(ns, cands)
        v = per[cls]
        mark = " <- ตอนนี้" if t == old else ""
        print(f" {t:<7} {s:.4f}  {v['f1']:.3f}    {v['tp']:3d} {v['fp']:5d} {v['fn']:4d}{mark}")


def sweep_prompt(cls, prompt_list):
    """ลองคำค้นหลายคำของแบบเดียว (ทีละคำ, เกณฑ์ตาม script.py)"""
    ns, _ = load()
    prompts, _ = siitec_ui.parse_prompts(app.prompt_area.value, ds.classes)
    print(f"{cls}  (เกณฑ์ {ns['THRESHOLD'][cls]})")
    for p in prompt_list:
        trial = dict(prompts, **{cls: [p]})
        s, per = evaluate(ns, app.finder.find(ds.cache, ds.records, trial))
        v = per[cls]
        print(f" {s:.4f}  F1={v['f1']:.3f}  ถูก {v['tp']} ทักผิด {v['fp']} พลาด {v['fn']}   {p}")


# ---------------- ตัวอย่าง: แก้แล้วกด ▶ ----------------
sweep_threshold("hazelnut_crack", [0.02, 0.025, 0.031, 0.04, 0.05, 0.07])
sweep_prompt("metal_nut_bent", ["a dark bent tab", "a bent tab", "a folded metal tab", "a deformed tab edge"])

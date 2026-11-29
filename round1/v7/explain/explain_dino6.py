# Thai explanations for round1/dino_vi/script.py (line numbers = that file's line numbers).
# DINO-VI is v7_clean's code with new settings and two more checks in _rule_plausible, so every note from
# explain_clean.py is carried over through a line map (linemap.py); only the lines DINO-VI changed get new text.
import copy
from linemap import line_map
from explain_clean import GROUPS as _GROUPS, EXPL as _CLEAN

_M = line_map()
GROUPS = [(g, n, t) for g, n, t in _GROUPS]

EXPL = {}
for _f, _e in _CLEAN.items():
    _e = copy.deepcopy(_e)
    _e["lines"] = {_M[k]: v for k, v in _e["lines"].items()}   # every note maps (checked: 253/253)
    EXPL[_f] = _e

# STANDOUT is empty in DINO-VI (it raised the training score but lowered cross-validation)
EXPL["_rule_evidence"]["lines"][_M[463]] = "STANDOUT (v6) · DINO-VI ไม่ใช้ (ว่าง) จึงไม่วนเลย"
EXPL["_rule_need"]["lines"][_M[472]] = "เกณฑ์ปกติของแบบนี้ (STANDOUT ว่างใน DINO-VI จึงไม่บวกอะไร)"
EXPL["_rule_need"]["what"] = ("คำนวณเกณฑ์ที่กรอบต้องผ่าน: เริ่มจาก THRESHOLD แล้วลดลงได้สามทางถ้าภาพมีหลักฐานตรงกรอบนั้น: "
                              "พิกเซลสี, บริเวณมืด (รอยแตก), กฎสองชั้น")

EXPL["my_filter"]["why"] = ("ระบบของผู้จัดเรียกฟังก์ชันนี้กับทุกภาพเมื่อกด Run ภายในเวลา 120 วินาที ตั้งแต่ตั้งต้น (0.123) "
                             "ถึง DINO-VI (ชุดฝึก 0.874 · ภาพหมุน 0.843 · Colab GPU ≈ 0.857) "
                             "ทุกการเปลี่ยนแปลงเกิดในฟังก์ชันนี้หรือฟังก์ชันที่มันเรียก")

# two new checks in _rule_plausible (DINO-VI lines 513-519)
p = EXPL["_rule_plausible"]
p["what"] = ("ตรวจว่ากรอบเป็นไปได้สำหรับจุดเสียแบบนั้น: ขนาด, ระยะจากกลางภาพ, จุดกลางอยู่บนเปลือก, ไม่อยู่บนขั้วผิวหยาบ "
             "และ (DINO-VI) ตรงนั้นต้องผิดปกติพอ (สีเปื้อน/รอยขีด) กับรอยแตกกรอบใหญ่ต้องเห็นเนื้อในสีมืด")
p["why"] = ("เดิมอยู่ใน my_filter บรรทัด 516–530 ของ v7 · DINO-VI เพิ่มสองข้อท้าย: ทั้งสองวัดจากภาพ ไม่ขึ้นกับการหมุน "
            "ทำให้ชุดหมุน 0.829 → 0.843 และ cross-validation 0.757 → 0.772")
p["lines"].update({
    513: "DINO-VI: สีเปื้อนและรอยขีด ตรงกรอบต้องผิดปกติ (แผนที่ความไม่สมมาตร) ≥ 2.5 / 1.2",
    514: "ต่ำกว่า = ตรงนั้นดูเหมือนส่วนอื่นของน็อต (กรอบถูกต่ำสุด 3.9 / 1.7 · ทักผิด 1.0 / 0.7)",
    515: "DINO-VI: รอยแตก ต้องเห็นเนื้อในสีมืดที่เผยออก",
    516: "CRACK_DARK = (0.3, 0.0, 0.07): แบ่งกรอบเล็ก/ใหญ่ที่ 30% ของภาพ",
    517: "กรอบใหญ่ต้องมืด ≥ 7% · กรอบเล็กไม่ตรวจ (ช่วงที่ได้ผลแคบเกิน)",
    518: "สัดส่วนบริเวณมืดในกรอบ (รอยแตกจริง 7.8–17.9% · ทักผิดบนลูกปกติ 1.5–6%)",
    519: "ไม่มีเนื้อในสีมืด = เปลือกปกติ ตัดทิ้ง",
})

if __name__ == "__main__":
    src = open("/home/user/siteckm/round1/dino_vi/script.py").read().splitlines()
    for f in ("_rule_evidence", "_rule_need", "_rule_plausible"):
        for k in sorted(EXPL[f]["lines"]):
            print(f"{f:16s} {k:4d} {src[k - 1].strip()[:60]:60s} | {EXPL[f]['lines'][k][:50]}")

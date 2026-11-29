# เดินโค้ดทีละบรรทัด (ตอนนี้: DINO-VII)

หน้าเว็บอธิบายทั้ง 33 ฟังก์ชันใน `../script.py` พร้อมเล่นการทำงานจริงทีละบรรทัดบนภาพชุดฝึก 7 ภาพ

- `page/index.html` + `page/trace.json` = หน้าเว็บ (เปิดผ่าน http server เช่น `python -m http.server` ในโฟลเดอร์ `page/`)
- สร้างใหม่: `pick_samples.py` (เลือกภาพ) → `trace_v7.py trace_data.json` (บันทึกทีละบรรทัดด้วย sys.settrace) → `build_data.py` (รวมคำอธิบายจาก `explain_text.py`)

## เปิดบน GitHub
สำเนาสำหรับ GitHub Pages อยู่ที่ `docs/` (สร้างด้วย `python round1/v7/explain/build_docs.py` ทุกครั้งที่แก้ `page/`)
เปิด Pages: Settings → Pages → Build and deployment → Source: Deploy from a branch → Branch: `claude/pensive-meitner-0gkq09` โฟลเดอร์ `/docs` → Save
แล้วเปิดที่ https://b00001.github.io/SIITecHA_diNOO/ (แท็บการแปลงภาพ: https://b00001.github.io/SIITecHA_diNOO/#transforms)

ตั้งแต่ commit นี้ หน้าเว็บเดินโค้ดใช้ `round1/v7_clean/script.py` (ผลเท่า v7) · คำอธิบายอยู่ใน `explain_clean.py` · เลขบรรทัดในแท็บการแปลงภาพถูกแปลงเป็นของไฟล์ใหม่แล้ว

## ตอนนี้ใช้ DINO-VI
- หน้าเว็บเดินโค้ด `round1/dino_vi/script.py` (ตัวที่ใช้ส่ง) · `trace_v7.py` ชี้ไปที่ `dino_vi/` · `build_data.py` ใช้คำอธิบายจาก `explain_dino6.py`
- `explain_dino6.py`: คำอธิบายรายบรรทัดของ v7_clean ทั้ง 253 บรรทัดย้ายมาตามเลขบรรทัดใหม่ด้วย `linemap.py` (difflib, ย้ายได้ครบทุกบรรทัด)
  + คำอธิบายใหม่ของสองข้อที่ DINO-VI เพิ่มใน `_rule_plausible` (บรรทัด 513–519) และบรรทัดที่พูดถึง STANDOUT (DINO-VI ไม่ใช้)
- แท็บการแปลงภาพ: เลขบรรทัด "ใช้ที่" 105 จุดแปลงเป็นของ DINO-VI ด้วย `linemap.py` (ทุกจุดอยู่ในฟังก์ชันเดิม) + เพิ่มที่ DINO-VI ใช้แผนที่ผิดปกติและบริเวณมืด
- สร้างใหม่: `python trace_v7.py trace_data.json` → `python build_data.py` → `python build_docs.py`


## ตอนนี้ใช้ DINO-VII (v6 ตัวสุดท้ายของลูป)
- หน้าเว็บเดินโค้ด `round1/dino_vii/script.py` · 71 ฟังก์ชัน (รวม `area`, `contain` ที่อยู่ใน `_rule_drop_containers`) · ภาพตัวอย่าง 17 ภาพ
- `samples_dino7.py`: ภาพเดิมบนหน้า + หนึ่งภาพต่อกฎใหม่ของ DINO-VII: `hole` (train_0089: รูเจาะตัดรอยแตก), `scratch` (train_0144: กรอบรอยขีดที่ครอบกรอบย่อย),
  `line` (train_0120: รอยขีดแนวเดียวกัน v2), `polar` (train_0124: ขวดบิ่นในพิกัดเชิงขั้ว v3), `fissure` (train_0070: เฮเซลนัทปกติ เงาโค้งไม่ใช่รอยแตก v3), `ink` (train_0020 ชุดหมุน: คราบหมึกเข้มเป็นสีเปื้อน ไม่ใช่ขางอ v4),
  `stain` (train_0020: กู้สีเปื้อนจากก้อนคราบ v5), `amber` (train_0059: broken_large บนวงแก้วสีส้มที่ยังครบ v5), `shatter` (train_0019 ชุดหมุน: ตัดเศษปลายรอยแตกใหญ่ v5),
  `shoulder` (train_0048 ชุดหมุน: เส้นพาดไหล่ขวด ปนเปื้อนไม่ใช่บิ่น v6)
  กฎที่ไม่ลดข้อผิดพลาดแล้ว (กฎใหม่ครอบภาพเดียวกัน) ใช้ภาพที่ปิดกฎแล้วกรอบยังเปลี่ยน หรือคงภาพเดิมบนหน้า
  ค้นชุดฝึกก่อน ถ้าไม่มีภาพที่กฎช่วยจึงค้นชุดหมุน (สองชุดใช้ชื่อไฟล์เดียวกัน ตัวอย่างจึงเก็บชื่อชุดไว้ด้วย)
  เลือกอัตโนมัติ: ภาพที่ปิดกฎนั้นแล้วผิดมากขึ้นที่สุด (สามภาพ v2/v3 ตรงกับที่เลือกด้วยมือใน 90982cf) · train_0089 ยังพลาดรูเจาะ (คะแนน 0.242 < 0.27) แต่กฎตัดรอยแตกที่ทักผิดออก
- `explain_dino7.py`: คำอธิบายของ DINO-VI ย้ายมาด้วย `linemap.py` (253/260 บรรทัด) · บรรทัดใหม่ผูกกับโค้ดด้วย `at(ฟังก์ชัน, ข้อความในบรรทัด)`
  ถ้า script.py เปลี่ยนแล้วหาไม่เจอหรือเจอหลายบรรทัด สคริปต์หยุดทันที
- `transforms_dino7.py`: เริ่มจาก transforms.json ของ DINO-VI (commit 0947bb0) ย้ายเลขบรรทัด แก้ t24/t26/t40 (บริเวณ/กรอบอ้างอิงใช้เลือกกรอบ OWLv2 เท่านั้น)
  + การแปลงใหม่ 4 แบบ (ความกลม/ความเต็มของจุดมืด · เลือกกรอบ OWLv2 ที่ตรงกับกรอบอ้างอิง · แนวแถบด้วย PCA (v2) · โปรไฟล์ตามมุมและ z (v3)) · ฟังก์ชัน v2/v3 ผูกกับการแปลงเดิมที่ใช้ (medianBlur, warpPolar, ค่ากลาง/MAD ต่อวง, high-pass) · คราบหมึกเข้ม (v4) · ช่วงมุมที่วงแก้วสีส้มขาด (v5) · เส้นสว่างแคบในแถบไหล่ขวด (v6) · รวม 49 แบบ รันซ้ำได้ผลเท่าเดิม
- สร้างใหม่ (ต้องมี `SIITEC_WORK` ที่มีภาพชุดฝึก + `cache.pt` และ `SIITEC_ORG` ตาม `round1/HANDOFF.md`):
  `python samples_dino7.py` → `python trace_v7.py trace_data.json` → `python build_data.py` → `python transforms_dino7.py` → `python build_docs.py`
  (Windows: ตั้ง `PYTHONUTF8=1`)

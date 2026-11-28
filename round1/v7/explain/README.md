# เดินโค้ด v7 ทีละบรรทัด

หน้าเว็บอธิบายทั้ง 33 ฟังก์ชันใน `../script.py` พร้อมเล่นการทำงานจริงทีละบรรทัดบนภาพชุดฝึก 7 ภาพ

- `page/index.html` + `page/trace.json` = หน้าเว็บ (เปิดผ่าน http server เช่น `python -m http.server` ในโฟลเดอร์ `page/`)
- สร้างใหม่: `pick_samples.py` (เลือกภาพ) → `trace_v7.py trace_data.json` (บันทึกทีละบรรทัดด้วย sys.settrace) → `build_data.py` (รวมคำอธิบายจาก `explain_text.py`)

## เปิดบน GitHub
สำเนาสำหรับ GitHub Pages อยู่ที่ `docs/` (สร้างด้วย `python round1/v7/explain/build_docs.py` ทุกครั้งที่แก้ `page/`)
เปิด Pages: Settings → Pages → Build and deployment → Source: Deploy from a branch → Branch: `claude/pensive-meitner-0gkq09` โฟลเดอร์ `/docs` → Save
แล้วเปิดที่ https://b00001.github.io/SIITecHA_diNOO/ (แท็บการแปลงภาพ: https://b00001.github.io/SIITecHA_diNOO/#transforms)

ตั้งแต่ commit นี้ หน้าเว็บเดินโค้ดใช้ `round1/v7_clean/script.py` (ผลเท่า v7) · คำอธิบายอยู่ใน `explain_clean.py` · เลขบรรทัดในแท็บการแปลงภาพถูกแปลงเป็นของไฟล์ใหม่แล้ว

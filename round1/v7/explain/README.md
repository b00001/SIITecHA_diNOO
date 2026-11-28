# เดินโค้ด v7 ทีละบรรทัด

หน้าเว็บอธิบายทั้ง 33 ฟังก์ชันใน `../script.py` พร้อมเล่นการทำงานจริงทีละบรรทัดบนภาพชุดฝึก 7 ภาพ

- `page/index.html` + `page/trace.json` = หน้าเว็บ (เปิดผ่าน http server เช่น `python -m http.server` ในโฟลเดอร์ `page/`)
- สร้างใหม่: `pick_samples.py` (เลือกภาพ) → `trace_v7.py trace_data.json` (บันทึกทีละบรรทัดด้วย sys.settrace) → `build_data.py` (รวมคำอธิบายจาก `explain_text.py`)

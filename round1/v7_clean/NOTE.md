# v7_clean — v7 ที่เคลียร์ technical debt (ผลลัพธ์เท่า v7)

- ค่าตั้งที่ใช้จริงอยู่ที่หัวไฟล์ที่เดียว (ลบบล็อก v6 ท้ายไฟล์ที่เขียนทับค่าด้านบน)
- ลบโค้ดของการทดลองที่ปิดอยู่: ภาพละแบบเดียว, SIZE_RELABEL, HOLE_GROW, cv_add/find_colour, WBF union/WBF_PER,
  evidence+yield, SECOND_MULT, ARBITRATE ratio/ARB_PAIRS, PRINT_MODE/COLOR_MODE
- รวมโค้ดซ้ำ: _shrink, _otsu, _fill_largest, _centroid, _box_region (box_frac รวมเข้า box_mean)
- my_filter แยกเป็นขั้น _rule_* (8 ขั้นตามหัวไฟล์)
- cache: ฟังก์ชันใน cache รับค่าเป็นพารามิเตอร์จริง (_colour, _print) · ลายนิ้วมือโค้ดคิดจากทุกฟังก์ชันอัตโนมัติ
  รวมค่า default และคำนวณครั้งเดียวต่อการกด Run (แทนรายชื่อ _HELPERS ที่ต้องแก้มือ)
- ไม่ crash เมื่อหาชิ้นงานในภาพไม่เจอ
- ผู้ใช้รันแล้วได้ผลเท่าเดิม · สคริปต์เทียบอัตโนมัติ: experiments/check_same.py

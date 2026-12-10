# SIITec GPU bridge

ยืม GPU (NVIDIA) จากเครื่องเพื่อนมารัน OWLv2 ผ่าน SSH แล้วส่งผลกลับมาที่เครื่องทีม
บนเครื่องเพื่อนรันแค่ขั้นหากรอบของ OWLv2 (`set_cands.py`) ขั้นที่เหลือ (`my_filter`, sweep, CV, คิดคะแนน) รันบนเครื่องทีมเหมือนเดิม

การเชื่อมต่อผ่าน Tailscale เท่านั้น ไม่เปิดพอร์ตออกอินเทอร์เน็ต และเข้าได้ด้วยกุญแจ SSH ของทีมเท่านั้น

## สำหรับเพื่อนที่ให้ยืมเครื่อง

1. ติดตั้ง Tailscale จาก https://tailscale.com/download/windows แล้ว sign in
2. ดาวน์โหลด [`friend/SIITEC_GPU_BRIDGE.bat`](friend/SIITEC_GPU_BRIDGE.bat) (ปุ่ม Download raw file) เปิดอ่านก่อนได้ เป็นข้อความล้วน
3. ดับเบิลคลิก กด Yes ที่หน้าขอสิทธิ์ admin แล้วเลือกเมนู 1 โปรแกรมจะบอกก่อนว่าจะเปลี่ยนอะไรบ้าง
4. เปิด https://login.tailscale.com/admin/machines เลือกเครื่องนี้ แล้วกด Share... ส่งคำเชิญให้ทีม
5. ส่ง Tailscale IP ที่โปรแกรมแสดง (ขึ้นต้นด้วย 100.) ให้ทีม

เมนูอื่นในโปรแกรม:

| เมนู | ทำอะไร |
|---|---|
| 2 | ดูว่าใครเข้ามาเมื่อไร และ user `siitec` กำลังรันโปรแกรมอะไรอยู่ |
| 3 | หยุดชั่วคราว ตัดการเชื่อมต่อและปิดโปรแกรมของ `siitec` ทันที |
| 4 | เปิดใช้ต่อ |
| 5 | ถอนการติดตั้ง ลบ user `siitec` กับไฟล์ทั้งหมดของ user นี้ และคืนค่า SSH กับ firewall เดิม |

**สิ่งที่โปรแกรมเปลี่ยน:**
- ติดตั้ง OpenSSH Server ของ Windows และตั้งให้เปิดเองตอนเปิดเครื่อง
- สร้าง user ธรรมดาชื่อ `siitec` ที่ไม่มีสิทธิ์ admin รหัสผ่านสุ่มที่ไม่มีใครรู้ เข้าได้ด้วยกุญแจ SSH ของทีมเท่านั้น
- เพิ่ม firewall rule ที่รับพอร์ต 22 เฉพาะจากเครือข่าย Tailscale
- บันทึกสิ่งที่เปลี่ยนไว้ที่ `C:\ProgramData\siitec-bridge`

**ข้อจำกัด:**
- user `siitec` เปิดโฟลเดอร์ส่วนตัวของ user อื่นไม่ได้ตามสิทธิ์ปกติของ Windows
- ถ้าเครื่องนี้ใช้ OpenSSH Server อยู่ก่อนแล้ว โปรแกรมจะไม่แตะ firewall rule เดิมและไม่จำกัด user อื่น

## สำหรับทีม

ดับเบิลคลิก `BRIDGE.bat` จะเปิดเมนู หรือสั่งจาก terminal ก็ได้:

```powershell
python bridge\bridge.py connect 100.x.y.z
```

```powershell
python bridge\bridge.py install
```

```powershell
python bridge\bridge.py cands round1\dino_viii
```

| คำสั่ง | ทำอะไร |
|---|---|
| `connect IP` | บันทึกเครื่องเพื่อนเป็น SSH host `siitec-gpu` ใน `~/.ssh/config` แล้วตรวจ GPU |
| `install` | ทำครั้งเดียว: ลง Python 3.13.7 แยกไว้ใน user `siitec` พร้อม torch และ transformers เวอร์ชันเดียวกับ venv GPU ของทีม ส่งโค้ดผู้จัดกับภาพ 3 ชุด (ราว 67 MB) และโหลดน้ำหนัก OWLv2 |
| `cands FOLDER` | ส่ง `FOLDER/prompts.txt` ไปหากรอบบน train, rot และ var แบบ fp32 กับ fp16 แล้วดึงผลกลับมาที่ `$SIITEC_WORK/analysis/remote/` |
| `check`, `run "คำสั่ง"`, `push`, `pull`, `shell` | ตรวจเครื่อง, สั่ง PowerShell หนึ่งคำสั่ง, ส่งไฟล์, ดึงไฟล์, เปิด PowerShell บนเครื่องเพื่อน |

ผลของ `cands` ถูกคัดลอกไปที่ `analysis/cands_<tag>[_16].json` (train+rot สำหรับ `offline_sim.py`) และ `analysis/var_cands_<tag>[_16].json` (สำหรับ `test_set.py`)
ถ้ามีไฟล์ชื่อนั้นอยู่แล้ว จะไม่เขียนทับ ไฟล์จากเครื่องเพื่อนยังอยู่ใน `analysis/remote/`

กุญแจของทีมอยู่ที่ `~/.ssh/siitec_gpu_ed25519` ใน repo มีแค่ public key ซึ่งฝังอยู่ในไฟล์ `.bat` ห้ามส่งไฟล์ที่ไม่มี `.pub` ให้ใคร

คะแนน fp16 ขึ้นกับรุ่นการ์ด ก่อนใช้จริงให้รัน `cands round1/dino_viii` แล้วคิดคะแนนจากไฟล์ของเครื่องเพื่อนโดยตรง เทียบกับ 0.9460 (ชุดฝึก fp16 บน GTX 1650):

```powershell
python round1	ools	est_set.py $env:SIITEC_WORK\siitec_round1_train $env:SIITEC_WORKnalysisemote\dino_viii_d927dfea3d	rain_16.json round1\dino_viii
```

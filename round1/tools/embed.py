"""Embed a picture set with OWLv2 once and save the cache that h2.py / robust.py load.
usage: python embed.py SET_FOLDER OUT.pt [--fp16]
  float32 (CPU/GPU) gives the numbers in ALL_DATA.md; --fp16 is what Colab's GPU uses (cache16.pt / cache16_rot.pt)
  CPU: ~11 min per set of 178 pictures (float32), ~12 min (float16); GPU: about 1 min"""
import os, sys, json, torch
sys.path.insert(0, os.environ.get("SIITEC_ORG", "/home/user/siitec-hackathon-2026/round1"))
import siitec_owl as so
torch.set_num_threads(os.cpu_count() or 4)
folder, out = sys.argv[1], sys.argv[2]
F = so.Finder()
if os.environ.get("H2_FP32_GPU") == "1" and "--fp16" not in sys.argv:   # float32 on a GPU
    F.dtype = torch.float32; F.model = F.model.to(torch.float32)
if "--fp16" in sys.argv:
    F.dtype = torch.float16; F.model = F.model.to(torch.float16)
recs = json.load(open(os.path.join(folder, "labels.json")))["images"]
c = F.embed_pictures(os.path.join(folder, "images"), recs, batch=4, progress=lambda a, b: print(a, b, flush=True) if a % 40 == 0 else None)
torch.save(c, out); print("saved", out)

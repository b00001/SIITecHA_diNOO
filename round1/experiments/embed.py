import sys, time, torch
sys.path.insert(0, "/home/user/siitec-hackathon-2026/round1")
import siitec_owl as so
torch.set_num_threads(4)
folder, recs, classes = so.load_set("train", "/home/user/work")
print(len(recs), classes, flush=True)
f = so.Finder()
t = time.time()
cache = f.embed_pictures(folder, recs, batch=4, progress=lambda i, n: print(i, n, round(time.time()-t), flush=True))
torch.save(cache, "/home/user/work/cache.pt")
print("done", time.time() - t)

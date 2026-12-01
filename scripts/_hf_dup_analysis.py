from pathlib import Path
import hashlib
import numpy as np, pandas as pd
from collections import defaultdict, Counter

ROOT = Path.cwd()
raw = ROOT / "data" / "raw"
tr = np.load(raw / "hf_train_images.npy"); trl = np.load(raw / "hf_train_labels.npy")
te = np.load(raw / "hf_test_images.npy"); tel = np.load(raw / "hf_test_labels.npy")

def sha(a): return hashlib.sha1(np.ascontiguousarray(a).tobytes()).hexdigest()

# CSV labels
csv_dir = raw / "dataset" / "extracted"
csv_trl = pd.read_csv(csv_dir / "csvTrainLabel 60k x 1.csv", header=None).iloc[:,0].to_numpy()
csv_tel = pd.read_csv(csv_dir / "csvTestLabel 10k x 1.csv", header=None).iloc[:,0].to_numpy()
print("CSV label range train", csv_trl.min(), csv_trl.max(), "unique", np.unique(csv_trl))
print("CSV label range test", csv_tel.min(), csv_tel.max(), "unique", np.unique(csv_tel))
print("first 10 csv train labels", csv_trl[:10].tolist())
print("first 10 hf train labels", trl[:10].tolist())

# Map CSV rows
def csv_imgs(path, n):
    return pd.read_csv(path, header=None, dtype=np.uint8).to_numpy(copy=True).reshape(n,28,28).transpose(0,2,1)
ctr = csv_imgs(csv_dir / "csvTrainImages 60k x 784.csv", 60000)
cte = csv_imgs(csv_dir / "csvTestImages.csv", 10000)

def analyze_map(name, hf_imgs, hf_labs, csv_arr, csv_labs):
    idx = {}
    for i, a in enumerate(csv_arr):
        idx.setdefault(sha(a), []).append(i)
    mapping = []
    missing = 0
    for i, a in enumerate(hf_imgs):
        rows = idx.get(sha(a))
        if not rows:
            missing += 1; mapping.append(-1); continue
        # choose first row whose label matches, else first
        match = next((r for r in rows if csv_labs[r] == hf_labs[i]), rows[0])
        mapping.append(match)
    mapping = np.array(mapping)
    found = mapping >= 0
    print(name, "missing", missing)
    print(name, "order identity", int((mapping == np.arange(len(mapping))).sum()), "of", len(mapping))
    same_label = csv_labs[mapping[found]] == hf_labs[found]
    print(name, "label agreement", int(same_label.sum()), "of", int(found.sum()),
          "disagreements", int((~same_label).sum()))
    if (~same_label).any():
        bad = np.flatnonzero(found)[~same_label][:10]
        for b in bad:
            print("  hf", b, "hf_label", hf_labs[b], "csv_row", mapping[b], "csv_label", csv_labs[mapping[b]])
    missing_idx = np.flatnonzero(~found)
    print(name, "missing hf indices", missing_idx[:20].tolist(), "n", len(missing_idx))
    return mapping

mtr = analyze_map("train", tr, trl, ctr, csv_trl)
mte = analyze_map("test", te, tel, cte, csv_tel)

# which csv rows are not represented?
print("CSV train rows unused", len(set(range(60000)) - set(mtr[mtr>=0].tolist())))
print("CSV test rows unused", len(set(range(10000)) - set(mte[mte>=0].tolist())))
unused_tr = sorted(set(range(60000)) - set(mtr[mtr>=0].tolist()))
unused_te = sorted(set(range(10000)) - set(mte[mte>=0].tolist()))
print("unused train rows", unused_tr[:20], "labels", csv_trl[unused_tr].tolist()[:20])
print("unused test rows", unused_te[:20], "labels", csv_tel[unused_te].tolist()[:20])
print("hf order sorted?", bool(np.all(np.diff(mtr) > 0)), "csv->hf train mapping is permutation?", len(set(mtr.tolist())) == len(mtr))

# duplicate groups
def dup_groups(imgs, labs):
    groups = defaultdict(list)
    for i, a in enumerate(imgs): groups[sha(a)].append(i)
    dups = {h: g for h, g in groups.items() if len(g) > 1}
    print("duplicate groups", len(dups), "extra rows", sum(len(g)-1 for g in dups.values()),
          "largest", max((len(g) for g in dups.values()), default=1))
    conflict = 0
    conflict_rows = 0
    for h, g in dups.items():
        if len(set(labs[g].tolist())) > 1:
            conflict += 1; conflict_rows += len(g)
    print("duplicate groups with conflicting labels", conflict, "rows involved", conflict_rows)
    sizes = Counter(len(g) for g in dups.values())
    print("group size histogram", dict(sorted(sizes.items())))
    return dups
print("=== train duplicates ==="); dtr = dup_groups(tr, trl)
print("=== test duplicates ==="); dte = dup_groups(te, tel)

# cross split exact
trh = defaultdict(list)
for i,a in enumerate(tr): trh[sha(a)].append(i)
teh = defaultdict(list)
for i,a in enumerate(te): teh[sha(a)].append(i)
common = set(trh) & set(teh)
print("cross exact common hashes", len(common))
for h in list(common)[:20]:
    print("  train rows", trh[h], "labels", trl[trh[h]].tolist(), "test rows", teh[h], "labels", tel[teh[h]].tolist())

# bbox and intensity stats on raw
def stats(imgs, name):
    flat = imgs.reshape(len(imgs), -1)
    print(name, "pixel min/max/mean/std", flat.min(), flat.max(), round(float(flat.mean()),3), round(float(flat.std()),3))
    print(name, "per-image min mean", round(float(flat.min(1).mean()),3), "per-image max mean", round(float(flat.max(1).mean()),3))
    bboxes=[]
    for a in imgs[::20]:
        ys,xs = np.nonzero(a > 32)
        if len(xs)==0: bboxes.append((0,0,0,0)); continue
        bboxes.append((int(xs.min()),int(ys.min()),int(xs.max()-xs.min()+1),int(ys.max()-ys.min()+1)))
    b=np.array(bboxes)
    print(name, "bbox x min/med/max", np.percentile(b[:,0],[0,50,100]).tolist(),
          "y", np.percentile(b[:,1],[0,50,100]).tolist(),
          "w", np.percentile(b[:,2],[0,50,100]).tolist(),
          "h", np.percentile(b[:,3],[0,50,100]).tolist())
    print(name, "foreground fraction >32", round(float((flat>32).mean()),4))
stats(tr,"train"); stats(te,"test")

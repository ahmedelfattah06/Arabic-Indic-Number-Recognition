from pathlib import Path
import hashlib, json, time
import numpy as np, pandas as pd
from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[1]
raw = ROOT / "data" / "raw"
t0 = time.time()
ds = load_dataset("MagedSaeed/MADBase")
print("loaded", ds, f"{time.time()-t0:.1f}s")

def stack(split):
    n = len(split)
    out = np.empty((n, 28, 28), dtype=np.uint8)
    labels = np.empty(n, dtype=np.int64)
    for i in range(n):
        out[i] = np.asarray(split[i]["image"], dtype=np.uint8)
        labels[i] = split[i]["label"]
    return out, labels

hf = {}
for name in ("train", "test"):
    hf[name] = stack(ds[name])
    print(name, hf[name][0].shape, f"{time.time()-t0:.1f}s")

for name, (imgs, labs) in hf.items():
    np.save(raw / f"hf_{name}_images.npy", imgs)
    np.save(raw / f"hf_{name}_labels.npy", labs)
    print(name, "dtype", imgs.dtype, "min", imgs.min(), "max", imgs.max(),
          "mean", float(imgs.mean()), "unique labels", np.unique(labs),
          "counts", np.bincount(labs).tolist())

def sha(a):
    return hashlib.sha1(np.ascontiguousarray(a).tobytes()).hexdigest()

for name, (imgs, labs) in hf.items():
    hashes = [sha(a) for a in imgs]
    print(name, "unique hashes", len(set(hashes)), "of", len(hashes))
    # blank images
    print(name, "blank", int((imgs.reshape(len(imgs), -1).max(axis=1) == 0).sum()))

tr_h = set(sha(a) for a in hf["train"][0])
te_h = set(sha(a) for a in hf["test"][0])
print("cross-split exact hash overlap", len(tr_h & te_h))

# --- compare to CSV mirror ---
def read_csv_images(path, n):
    df = pd.read_csv(path, header=None, dtype=np.uint8)
    v = df.to_numpy(dtype=np.uint8, copy=True)
    print("csv", path.name, v.shape)
    return v.reshape(n, 28, 28).transpose(0, 2, 1)

csv_dir = raw / "dataset" / "extracted"
for name, (imgs, labs), fname in (
    ("train", hf["train"], "csvTrainImages 60k x 784.csv"),
    ("test", hf["test"], "csvTestImages.csv"),
):
    n = 60000 if name == "train" else 10000
    csv = read_csv_images(csv_dir / fname, n)
    csv_lab = pd.read_csv(csv_dir / ("csvTrainLabel 60k x 1.csv" if name == "train" else "csvTestLabel 10k x 1.csv"), header=None).iloc[:, 0].to_numpy()
    # Direct row alignment?
    same = np.array_equal(csv[:len(imgs)], imgs)
    print(name, "direct prefix pixel-equal:", same)
    # compare labels row by row; find first mismatch
    eq = csv_lab[:len(imgs)] == labs
    print(name, "label prefix equal:", bool(eq.all()), "first mismatch", int(np.argmin(eq)) if not eq.all() else None)
    # Hash mapping both orientations
    for orient, arr in (("transpose", csv), ("raw", csv.transpose(0, 2, 1))):
        idx = {}
        for i, a in enumerate(arr):
            idx.setdefault(sha(a), i)
        hit = 0
        missing = []
        for i, a in enumerate(imgs):
            h = sha(a)
            if h in idx:
                hit += 1
            else:
                missing.append(i)
        print(name, orient, "matches", hit, "of", len(imgs), "missing", missing[:10], "n_missing", len(missing))
print("elapsed", f"{time.time()-t0:.1f}s")

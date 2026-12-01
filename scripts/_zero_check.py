from pathlib import Path
import numpy as np
root=Path.cwd()
raw=np.load(root/"data/raw/hf_madbase/train/images.npy"); y=np.load(root/"data/raw/hf_madbase/train/labels.npy")
chars=" .:-=+*#%@"
print("per-class center 8x8 ink fraction (median), border-dark fraction")
for d in range(10):
    sub=raw[y==d]
    centers=(sub[:,10:18,10:18]>32).mean(axis=(1,2))
    print(f"class {d}: center_fill_median={np.median(centers):.3f} mean={centers.mean():.3f} p10={np.percentile(centers,10):.3f} p90={np.percentile(centers,90):.3f}")
for d in [0,5]:
    print(f"--- class {d} individual samples ---")
    ids=np.flatnonzero(y==d)[:3]
    for i in ids:
        print(f"idx {i}")
        for row in raw[i]:
            print("".join(chars[min(9,int(v)*10//256)] for v in row))

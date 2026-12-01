import json, numpy as np
from collections import Counter
from datasets import load_dataset
ds = load_dataset("MagedSaeed/MADBase")
print(ds)
for split in ds:
    print(split, "features:", ds[split].features)
    print(split, "num_rows:", ds[split].num_rows)
    labels = ds[split]["label"]
    print(split, "label counts:", dict(sorted(Counter(labels).items())))
    im = ds[split][0]["image"]
    print("first image mode/size:", im.mode, im.size, im.format)
    arr = np.array(im)
    print("first pixel dtype/min/max/mean:", arr.dtype, arr.min(), arr.max(), float(arr.mean()))
    print("first label:", ds[split][0]["label"])

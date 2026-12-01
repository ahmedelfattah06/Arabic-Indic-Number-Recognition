from pathlib import Path
import numpy as np
root=Path.cwd()
raw=np.load(root/"data/raw/hf_madbase/train/images.npy"); y=np.load(root/"data/raw/hf_madbase/train/labels.npy")
chars=" .:-=+*#%@"
def show(img,title):
    print("=== "+title+" ===")
    for row in img:
        print("".join(chars[min(9,int(v)*10//256)] for v in row))
for d in [0,5,1,2,3,4,6,7,8,9]:
    m=raw[y==d].mean(0)
    show(m,f"class {d} mean (n={int((y==d).sum())})")
# first sample of class 0 and class 5
for d in [0,5]:
    idx=np.flatnonzero(y==d)[0]
    show(raw[idx],f"class {d} sample idx {idx}")

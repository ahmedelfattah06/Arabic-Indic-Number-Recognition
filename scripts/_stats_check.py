from pathlib import Path
import numpy as np
root=Path.cwd()
raw=np.load(root/"data/raw/hf_madbase/train/images.npy"); ry=np.load(root/"data/raw/hf_madbase/train/labels.npy")
can=np.load(root/"data/processed/train/images.npy"); cy=np.load(root/"data/processed/train/labels.npy")
print("raw",raw.shape,raw.dtype,"canonical",can.shape,can.dtype)
# polarity: border medians raw
bm=[]
for a in raw[::20]:
    b=np.concatenate([a[:2].ravel(),a[-2:].ravel(),a[:,:2].ravel(),a[:,-2:].ravel()])
    bm.append(np.median(b))
bm=np.array(bm)
print("raw border median: min/median/max",bm.min(),np.median(bm),bm.max(),"fraction >110",float((bm>110).mean()))
# per-class stats canonical
for d in range(10):
    sub=can[cy==d]
    flat=sub.reshape(len(sub),-1)
    area=(flat>32).sum(1)
    bboxes=[]
    for a in sub[::10]:
        ys,xs=np.nonzero(a>32)
        bboxes.append((xs.max()-xs.min()+1, ys.max()-ys.min()+1))
    b=np.array(bboxes)
    print(f"class {d}: n={len(sub)} ink_px median={np.median(area):.0f} mean={area.mean():.1f} bbox_w_med={np.median(b[:,0]):.0f} bbox_h_med={np.median(b[:,1]):.0f}")
# raw per class ink area
print("--- raw ---")
for d in range(10):
    sub=raw[ry==d]; flat=sub.reshape(len(sub),-1); area=(flat>32).sum(1)
    print(f"class {d}: n={len(sub)} ink_px median={np.median(area):.0f} mean={area.mean():.1f}")
# canonicalization fidelity: compare raw vs canonical (same source index? processed deduped/reordered, so match by content? skip)
print("canonical pixel range",can.min(),can.max(),"mean",can.mean())
print("distinct values per image median",np.median([len(np.unique(a)) for a in can[::50]]))
blank=(can.reshape(len(can),-1).max(1)==0).sum(); print("blank",blank)
# center of mass offsets
offs=[]
for a in can[::20]:
    f=a.astype(np.float32); t=f.sum()
    ys,xs=np.indices(f.shape); cx=(f*xs).sum()/t; cyy=(f*ys).sum()/t
    offs.append((cx-13.5,cyy-13.5))
o=np.array(offs); print("COM offset mean",o.mean(0),"std",o.std(0),"max abs",np.abs(o).max(0))

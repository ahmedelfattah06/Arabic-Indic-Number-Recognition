from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
root=Path.cwd()
tr=np.load(root/"data/processed/train/images.npy"); y=np.load(root/"data/processed/train/labels.npy")
rng=np.random.default_rng(42)
fig,axes=plt.subplots(10,10,figsize=(10,10))
for d in range(10):
    idx=np.flatnonzero(y==d)
    pick=rng.choice(idx,10,replace=False)
    for j,i in enumerate(pick):
        ax=axes[d,j]; ax.imshow(tr[i],cmap="gray",vmin=0,vmax=255); ax.axis("off")
    axes[d,0].set_ylabel(str(d),rotation=0,labelpad=15,fontsize=12)
fig.suptitle("Canonical processed train samples (10 per class)",fontsize=14)
fig.tight_layout()
fig.savefig(root/"reports/figures/_check_canonical.png",dpi=120)
# raw HF
raw=np.load(root/"data/raw/hf_madbase/train/images.npy"); rawy=np.load(root/"data/raw/hf_madbase/train/labels.npy")
fig,axes=plt.subplots(10,10,figsize=(10,10))
for d in range(10):
    idx=np.flatnonzero(rawy==d)
    pick=rng.choice(idx,10,replace=False)
    for j,i in enumerate(pick):
        ax=axes[d,j]; ax.imshow(raw[i],cmap="gray",vmin=0,vmax=255); ax.axis("off")
    axes[d,0].set_ylabel(str(d),rotation=0,labelpad=15,fontsize=12)
fig.suptitle("Raw HF train samples (10 per class)",fontsize=14)
fig.tight_layout()
fig.savefig(root/"reports/figures/_check_raw.png",dpi=120)
# class 0 zoom
fig,axes=plt.subplots(3,10,figsize=(12,4))
idx=np.flatnonzero(y==0); pick=rng.choice(idx,30,replace=False)
for ax,i in zip(axes.ravel(),pick):
    ax.imshow(tr[i],cmap="gray",vmin=0,vmax=255); ax.axis("off")
fig.suptitle("Canonical class ٠ samples (Arabic-Indic zero is a dot)")
fig.tight_layout(); fig.savefig(root/"reports/figures/_check_zero.png",dpi=130)
# per-class mean raw
fig,axes=plt.subplots(1,10,figsize=(15,2))
for d in range(10):
    axes[d].imshow(raw[rawy==d].mean(0),cmap="gray"); axes[d].set_title(str(d)); axes[d].axis("off")
fig.suptitle("Raw per-class mean images")
fig.tight_layout(); fig.savefig(root/"reports/figures/_check_means.png",dpi=130)
print("saved")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import csv
from pathlib import Path
data=list(csv.DictReader(open("results/cases.csv",encoding="utf-8-sig")))
labels=[f"Pi0.5_{a}_epoch{e}_resume" for a in ("originPh","augPh") for e in [10,15]]
v=[[int(r["success"]) for r in sorted(data,key=lambda r:int(r["episode"])) if r["group"]==l] for l in labels]
fig,ax=plt.subplots(figsize=(8.6,1.6),layout="constrained")
ax.imshow(v,aspect="auto",interpolation="nearest",cmap=matplotlib.colors.ListedColormap(["#f5caab","#16677b"]))
ax.axhline(1.5,c="white",lw=2)
ax.set_yticks(range(4),labels,fontsize=10)
ax.set_xticks([0,4,9,14,19,24,29,34,39],[1,5,10,15,20,25,30,35,40])
ax.set_xlabel("Scene ID")
ax.spines[:].set_visible(False)
fig.savefig("figures/phasecases.pdf")

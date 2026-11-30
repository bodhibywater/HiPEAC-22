#!/usr/bin/env python3
"""Recreate quantitative paper figures directly from the archived result tables."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "results/temporal_study"
NEW = ROOT / "results/submission_controls"
BLUE, ORANGE, GREEN, GREY, DARK = "#205c83", "#b45f23", "#34766b", "#7c8590", "#1a2933"
plt.rcParams.update({"font.family":"serif","font.serif":["DejaVu Serif"],"font.size":8,"axes.labelsize":8,"axes.titlesize":8,"legend.fontsize":7,"xtick.labelsize":7,"ytick.labelsize":7,"pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":0.6,"grid.linewidth":0.4,"grid.alpha":.35,"savefig.pad_inches":.025})

def read_pass(path):
    """Reject failed configurations rather than silently plotting them."""
    rows = pd.read_csv(path)
    if not rows.status.eq("PASS").all():
        raise ValueError(f"Non-passing run in {path}")
    return rows

def save(fig, out, name):
    """Write a vector PDF."""
    fig.savefig(out / (name + ".pdf"), bbox_inches="tight")
    plt.close(fig)

def main():
    """Recreate the real-trace opportunity, controls, factorial, recurrence and counters."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("paper_figures"))
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    r = pd.read_csv(OLD / "B_64/temporal_reuse.csv")
    fig, ax = plt.subplots(figsize=(3.43,1.70),layout="constrained")
    for layer,color,marker,style in [("L1",BLUE,"o","-"),("L2",ORANGE,"s","--")]:
        d = r[r.layer.eq(layer)]
        ax.plot(range(5),100*(1-d.U_B/d.S),style,marker=marker,color=color,lw=1.4,ms=4,label=layer+" (synaptic layer)")
    ax.set_xticks(range(5),d.B); ax.set_ylim(0,100); ax.set_yticks([0,25,50,75,100])
    ax.set_xlabel("Temporal window $W$ (steps)"); ax.set_ylabel("Ideal loads removed (%)")
    ax.grid(axis="y"); ax.legend(loc="lower right",frameon=False); save(fig,out,"recurrence")

    # Same binary and workload; choose fastest among all six conventional kernels.
    c = read_pass(NEW/"Controls_64/summary.csv")
    base = c.loc[c.family.eq("baseline"),"cycles"].min()
    labels = ["LMUL1 acc1","LMUL1 acc2","LMUL1 acc4","LMUL2 acc1","LMUL2 acc2","LMUL2 acc4","8/2 shared/reg"]
    vals = base/c.cycles
    fig,ax = plt.subplots(figsize=(3.43,1.85),layout="constrained")
    y=np.arange(len(c)); ax.barh(y,vals,color=[GREY]*3+[BLUE]*3+[GREEN],height=.65)
    ax.invert_yaxis(); ax.set_yticks(y,labels); ax.set_xlim(0,2.38); ax.axvline(1,color="#5b6268",ls="--",lw=.7)
    ax.set_xlabel("Speedup over LMUL2 acc2"); ax.grid(axis="x"); ax.set_axisbelow(True)
    for yy,val in zip(y,vals): ax.text(val+.035,yy,f"{val:.2f}",va="center",fontsize=7)
    save(fig,out,"speedup64")

    # Original factorial must keep its original binary and normalisation.
    f=read_pass(OLD/"B_16/summary.csv")
    base=f.loc[f["mode"].eq("sparse_rvv_fused_acc4"),"cycles"].iloc[0]
    a=f.set_index("mode")
    pairs=[(w,g) for w in (2,4,8) for g in (1,2)]
    vals=np.array([[base/a.loc[f"sparse_rvv_tile{w}_m{g}_{s}_{r}","cycles"] for s in ("separate","shared") for r in ("mem","reg")] for w,g in pairs])
    fig,ax=plt.subplots(figsize=(3.43,2.15),layout="constrained")
    im=ax.imshow(vals,aspect="auto",cmap="YlGnBu",vmin=.65,vmax=2.5)
    ax.set_xticks(np.arange(4),["Sep.\nmem","Sep.\nreg","Shared\nmem","Shared\nreg"])
    ax.set_yticks(np.arange(6),[f"{w}, {g}" for w,g in pairs]); ax.set_ylabel("Window, LMUL"); ax.tick_params(length=0)
    for i in range(6):
        for j in range(4): ax.text(j,i,f"{vals[i,j]:.2f}",ha="center",va="center",fontsize=7.5,color="white" if vals[i,j]>1.85 else DARK)
    for spine in ax.spines.values(): spine.set_visible(False)
    fig.colorbar(im,ax=ax,shrink=.88,pad=.04,label="Speedup vs acc4"); save(fig,out,"factorial16")

    # Synthetic reference varies by activity pattern, not across patterns.
    r=read_pass(NEW/"Recurrence/summary.csv")
    patterns=["disjoint","random","repeated"]; x=np.arange(3)
    vals=r.pivot(index="pattern",columns="mode",values="cycles").loc[patterns]
    relative=vals.div(vals["acc1"],axis=0).rdiv(1)
    fig,ax=plt.subplots(figsize=(3.43,1.90),layout="constrained")
    for i,(mode,color,label) in enumerate([("acc1",GREY,"Conventional"),("separate",BLUE,"Separate"),("shared",GREEN,"Coalesced")]):
        ax.bar(x+(i-1)*.24,relative[mode],width=.22,color=color,label=label)
    ax.set_xticks(x,["Disjoint\n0%","Random\n35.3%","Repeated\n87.5%"]); ax.set_ylim(0,2.35)
    ax.set_ylabel("Speedup"); ax.axhline(1,color="#555555",ls="--",lw=.7); ax.set_yticks([0,.5,1,1.5,2])
    ax.grid(axis="y"); ax.set_axisbelow(True)
    ax.legend(loc="upper center",bbox_to_anchor=(.5,1.18),ncol=3,frameon=False,handlelength=1.1,columnspacing=.7)
    for xx,v in zip(x+.24,relative["shared"]): ax.text(xx,v+.04,f"{v:.2f}",ha="center",fontsize=7)
    save(fig,out,"synthetic")

    # Include regressions as well as improvements.
    fields=["instructions","l1d_accesses","l1d_misses","l2_accesses","l2_misses","branch_mispredicts","lsq_full_events"]
    labels=["Instructions","L1D accesses","L1D misses","L2 accesses","L2 misses","Branch mispred.","LSQ full events"]
    a=c.set_index("mode"); y=np.arange(len(fields))
    vals=100*a.loc["sparse_rvv_tile8_m2_shared_reg",fields].astype(float)/a.loc["sparse_rvv_fused_m2_acc2",fields].astype(float)
    fig,ax=plt.subplots(figsize=(3.43,1.75),layout="constrained")
    ax.barh(y,vals,color=[GREEN if v<=100 else ORANGE for v in vals],height=.64)
    ax.axvline(100,color="#444444",ls="--",lw=.7); ax.set_yticks(y,labels); ax.invert_yaxis()
    ax.set_xlabel("Count relative to LMUL2 acc2 (%)"); ax.set_xlim(0,155); ax.set_xticks([0,50,100,150])
    ax.grid(axis="x"); ax.set_axisbelow(True)
    for yy,v in zip(y,vals): ax.text(v+2,yy,f"{v:.0f}",va="center",fontsize=7)
    save(fig,out,"counters64")

if __name__ == "__main__":
    main()

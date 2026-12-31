import numpy as np,pandas as pd,matplotlib as mpl;mpl.use("Agg");import matplotlib.pyplot as plt
from dfmc_engine import MODELS,sigma2
from airports import A as AP
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8.5,"axes.edgecolor":"#999","axes.linewidth":.7,"axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.color":"#e6e6e6","grid.linewidth":.6,"xtick.color":"#666","ytick.color":"#666","axes.labelcolor":"#191919","legend.frameon":False,"lines.linewidth":1.9,"axes.axisbelow":True})
C=dict(zip(MODELS,["#f47230","#00b894","#257de0","#6a4ce2","#ee7fac"]));LS=dict(zip(MODELS,["--","-","-","-","-."]))
def save(n): plt.savefig(f"fig/{n}.png",dpi=300,bbox_inches="tight",facecolor="w");plt.close()
e=np.linspace(5,90,300);fig,ax=plt.subplots(figsize=(5.6,3.2))
for k,m in MODELS.items(): ax.plot(e,np.sqrt(sigma2(e,m)),color=C[k],ls=LS[k],label=k)
ax.set(xlabel="Elevation (°)",ylabel="Total σ per satellite (m)",xlim=(5,90),ylim=(0,.9));ax.legend(ncol=2);save("sigma")
f=np.load("results/global.npz");V=f["VAL"];nt=int(f["nt"]);w=np.cos(np.radians(f["lat"]));w/=w.sum()
fig,axs=plt.subplots(1,3,figsize=(7.2,2.9),sharey=True)
for ax,s,t in zip(axs,("GPS-31","GPS+Galileo","GPS+Galileo+BDS"),"abc"):
    for k in MODELS:
        a=f[f"{s}/{k}/2"];ax.plot(V,100*((a==nt)*w[:,None]).sum(0),color=C[k],ls=LS[k],label=k)
    ax.set(title=f"({t}) {s}",xlabel="Vertical alert limit (m)",xlim=(1,14),ylim=(0,101))
axs[0].set_ylabel("Area with no unavailable epoch (%)");h,l=axs[0].get_legend_handles_labels()
fig.legend(h,l,ncol=5,loc="lower center",bbox_to_anchor=(.5,-.09));plt.tight_layout();save("val_curves")
g=np.load("results/steps.npz");nt3=int(g["nt"]);lab=["Legacy-2006","K multiplier","Clock states","Noise scaling","Airborne multipath","Spatial decorrelation"]
fig,ax=plt.subplots(figsize=(6,3));y=np.arange(6)[::-1]
for j,(k,o) in enumerate((("Dfree-600",.19),("Ifree-600",-.19))):
    ks=["GPS+Galileo/0 Legacy-2006/2"]+sorted(q for q in g.files if q.startswith(f"GPS+Galileo/{k}|") and q.endswith("/2"))
    v=[V[np.argmax((((g[q]==nt3)*w[:,None]).sum(0))>=.99)] for q in ks];print(k,v)
    ax.barh(y+o,v,.34,color=C[k],label=f"towards {k}")
    for yy,x in zip(y+o,v): ax.text(x+.06,yy,f"{x:.1f}",va="center",fontsize=8)
ax.set_yticks(y,[lab[0]]+["+ "+x for x in lab[1:]]);ax.grid(axis="y",visible=False);ax.set(xlabel="Supportable VAL, GPS+Galileo (m)",xlim=(0,6));ax.legend(loc="lower right",bbox_to_anchor=(1,.72));save("steps")
la=np.unique(f["lat"]);lo=np.unique(f["lon"]);cm=mpl.colors.LinearSegmentedColormap.from_list("b",["#eef6fe","#9dc8f7","#338ced","#1757ac","#0e3d7e"])
fig,axs=plt.subplots(2,1,figsize=(6,5.6),sharex=True)
for ax,k,t in zip(axs,("Dfree-600","Ifree-600"),"ab"):
    a=f[f"GPS+Galileo/{k}/2"];m=V[np.argmax(a==nt,1)].reshape(len(la),len(lo))
    print(k,"min VAL range",m.min(),m.max())
    p=ax.pcolormesh(lo,la,m,cmap=cm,vmin=1.5,vmax=6.5,shading="nearest");ax.grid(False)
    ax.set(title=f"({t}) GPS+Galileo, {k}",ylabel="Latitude (°)",ylim=(-85,85))
    for g,mk in(("Documented GBAS site","^"),("Major hub without documented GBAS","o")):
        ax.plot([q[3] for q in AP if q[5]==g],[q[2] for q in AP if q[5]==g],mk,ms=5,mfc="#f47230" if mk=="^" else "#ffffff",mec="#191919",mew=.7,ls="none",label=g)
axs[1].legend(loc="upper center",bbox_to_anchor=(.5,-.2),ncol=2)
axs[1].set_xlabel("Longitude (°)");fig.colorbar(p,ax=axs,label="Smallest VAL with no unavailable epoch (m)",shrink=.8);save("map")
z=np.load("results/crossover.npz");wl=np.cos(np.radians(z["lat"]))
def q95(x,w): o=np.argsort(x);c=np.cumsum(w[o]);return x[o][np.searchsorted(c,.95*c[-1])]
fig,axs=plt.subplots(1,2,figsize=(7,3),sharey=True)
for ax,s,t in zip(axs,("GPS+Galileo","GPS+Galileo+BDS"),"ab"):
    ww=wl[z[s+"/user"].astype(int)];iv_=q95(z[s+"/Ifree-600"],ww)
    ax.axhline(iv_,color=C["Ifree-600"],ls="--",label="Ifree-600, all satellites")
    for p,c,l in(("random","#00b894","Dfree-600, random losses"),("cluster","#257de0","Dfree-600, clustered losses"),("worst","#f47230","Dfree-600, worst-case losses")):
        ax.plot(range(15),[min(q95(z[f"{s}/{p}"][:,k],ww),99) for k in range(15)],color=c,marker="o",ms=3.5,label=l)
    ax.set(title=f"({t}) {s}",xlabel="Satellites excluded from Dfree-600",ylim=(0,8),xlim=(0,14))
axs[0].set_ylabel("95th percentile VPL (m)");h,l=axs[0].get_legend_handles_labels();fig.legend(h,l,ncol=2,loc="lower center",bbox_to_anchor=(.5,-.17));plt.tight_layout();save("losses")

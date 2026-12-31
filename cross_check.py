"""Independent checks and sensitivity of the break-even analysis."""
from cross_tab import *
import dfmc_engine as d, crossover as c, itertools
for s in ("GPS+Galileo","GPS+Galileo+BDS"):
    n=f[s+"/n"].astype(int);w=wl[f[s+"/user"].astype(int)];w=w/w.sum()
    for ref,sc in (("Ifree-600",1),("Ifree-600",.9),("Ifree-600",.8),("Ifree-600",.7),("Ifree-100",1)):
        for p in ("cluster","worst"):
            k=(f[f"{s}/{p}"]<=sc*f[s+"/"+ref][:,None]).sum(1)-1
            print(s,ref,sc,p,"min",k.min(),"p5",wq(k,w,.05),"med",wq(k,w,.5),"share k=0 %.4f%%"%(100*w[k==0].sum()),"share k<2 %.4f%%"%(100*w[k<2].sum()))
    print(s,"cases",len(n),"median VPL ratio Ifree/Dfree %.2f"%np.median(f[s+"/Ifree-600"]/f[s+"/random"][:,0]))
# brute force: random and worst-case exclusions rebuilt from scratch
C=d.constellations();rng=np.random.default_rng(5);la,lo=rng.uniform(-70,70,6),rng.uniform(-180,180,6);g=d.geometry(C["GPS+Galileo"],la,lo,rng.uniform(0,864000,5))
m=d.MODELS["Dfree-600"];worst=0;num=0
for t,p in itertools.product(range(5),range(6)):
    el,vis,L,cid=g[0][t,p],g[1][t,p],g[2][t,p],g[3][t,p]
    def pl(sel):
        cc=cid[sel];G=np.hstack([L[sel],(cc[:,None]==np.unique(cc)[None])*1.]);
        if len(cc)<G.shape[1] or np.linalg.matrix_rank(G)<G.shape[1]: return np.inf
        q=np.r_[np.tan(np.radians(3)),0,1,np.zeros(G.shape[1]-3)];return 5.847*np.sqrt(q@np.linalg.inv(G.T@(G/d.sigma2(el[sel],m)[:,None]))@q)
    sel=vis.copy()
    for k in range(8):
        v,r=c.solve(el[None],sel[None],L[None],cid[None],m,2,True);b=pl(sel);worst=max(worst,abs(v[0]-b)/b);num+=1
        rem=[pl(np.where(np.arange(len(sel))==j,False,sel)) if sel[j] else -1 for j in range(len(sel))]
        mm=max(rem);bad_=np.isfinite(mm) and not np.isclose(mm,r[0].max(),rtol=1e-6)
        if bad_: print('mismatch',t,p,'k',k,'n',sel.sum(),np.bincount(cid[sel]),'brute',mm,'engine',r[0].max(),'VPL',b)
        if not np.isfinite(b): break
        sel[int(np.argmax(rem))]=False
print("greedy brute-force check, cases",num,"max rel diff",worst)

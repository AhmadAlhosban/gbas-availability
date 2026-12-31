"""Summaries of results/crossover.npz"""
import numpy as np,pandas as pd
f=np.load("results/crossover.npz");wl=np.cos(np.radians(f["lat"]))
def wq(x,w,q): o=np.argsort(x);c=np.cumsum(w[o]);return x[o][np.searchsorted(c,q*c[-1])]
rows=[];av=[]
for s in ("GPS-31","Galileo-24","GPS+Galileo","GPS+Galileo+BDS"):
    n=f[s+"/n"].astype(int);w=wl[f[s+"/user"].astype(int)];w=w/w.sum();vi=f[s+"/Ifree-600"];nmin=4 if s in("GPS-31","Galileo-24") else 5
    for p in ("random","cluster","worst"):
        v=f[f"{s}/{p}"];k=(v<=vi[:,None]).sum(1)-1            # largest k with Dfree still at least as good
        rows.append((s,p,wq(n,w,.5),wq(k,w,.05),wq(k,w,.5),wq(k,w,.95),wq(k/n,w,.5),wq(n-k,w,.5),100*w[k==0].sum()))
        for j in range(v.shape[1]):
            rule5=np.where(n-j<nmin,vi,v[:,j]);r1=vi if j else v[:,0];best=np.minimum(vi,v[:,j])
            for V in (3.3,5.3,10.): av.append((s,p,j,V,*[100*w[x<=V].sum() for x in (r1,rule5,best)],wq(best,w,.5),wq(rule5,w,.95),wq(best,w,.95),wq(vi,w,.95)))
k=pd.DataFrame(rows,columns="set pattern n_med k05 k50 k95 frac50 nleft50 share_k0".split());a=pd.DataFrame(av,columns="set pattern k VAL first below best best50 below95 best95 ifree95".split())
k.to_csv("results/crossover_summary.csv",index=False);a.to_csv("results/switching_rules.csv",index=False)
if __name__=="__main__":
    print(k.round(3).to_string());b=a[a.k.isin([1,2,4,6,8,10,12,14])&a.set.str.contains(r"\+")&(a.VAL!=3.3)]
    print(b[b.pattern!="random"].round(2).to_string())

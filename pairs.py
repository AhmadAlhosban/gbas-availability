"""Exhaustive test: does the loss of ANY pair of satellites make Ifree-600 (all satellites) better than Dfree-600?"""
from crossover import *
def pj(a):
    alms,la,lo,tt=a; g=geometry(alms,la,lo,tt); nc=int(g[3].max())+1; el,vis,L,cid=[x.reshape((-1,)+x.shape[2:]) for x in g]
    vi=solve(el,vis,L,cid,MODELS["Ifree-600"],nc); D=MODELS["Dfree-600"]; w=np.zeros(len(vi)); w1=np.zeros(len(vi))
    for j in range(vis.shape[1]):
        u=vis.copy(); u[:,j]=False; v,r=solve(el,u,L,cid,D,nc,True); ok=vis[:,j]
        w1=np.where(ok,np.maximum(w1,v),w1); w=np.where(ok,np.maximum(w,r.max(-1)),w)
    n=vis.sum(-1); return np.stack([vi,w1,w,n*(n-1)/2])
if __name__=="__main__":
    C=constellations(); a,b=np.meshgrid(np.arange(-85,86,5.),np.arange(-180,180,10.),indexing="ij"); T=np.arange(0,10*86400,2400.)
    with Pool(2) as p:
        o=np.concatenate(p.map(pj,[(C["GPS+Galileo"],a.ravel(),b.ravel(),x) for x in np.array_split(T,90)],chunksize=1),1)
    vi,w1,w2,n=o; print("cases",len(vi),"pairs %.1f million"%(n.sum()/1e6))
    print("one loss: cases where fallback better",(w1>vi).sum(),"max ratio",(w1/vi).max()); print("two losses: cases where fallback better",(w2>vi).sum(),"max ratio",(w2/vi).max(),"99.9 pct",np.percentile(w2/vi,99.9))

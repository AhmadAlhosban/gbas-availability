"""When does the ionosphere-free fallback beat divergence-free positioning with satellites excluded?
For each user-epoch, k satellites are excluded from Dfree-600 (random, clustered in azimuth, or worst-case
greedy) and VPL_H0 is compared with Ifree-600 using all satellites in view.   python crossover.py"""
import sys,numpy as np,pandas as pd,time
from multiprocessing import Pool
from dfmc_engine import *
KMAX=24; PAT=("random","cluster","worst")

def solve(el,use,L,cid,m,ncon,removal=False,M=4,gpa=3.0):
    kv=KFFMD[M]; ohe=(cid[...,None]==np.arange(ncon)).astype(float)
    ghost=(ohe*use[...,None]).sum(1)<2
    u=use&~np.any(ghost[:,None,:]&(ohe>0),-1)
    G=np.concatenate([L,ohe],-1); w=np.where(u,1/sigma2(np.where(use,el,45.),m,M),0.)
    A=np.einsum("ani,an,anj->aij",G,w,G,optimize=True); i=np.arange(ncon); A[:,3+i,3+i]+=ghost
    need=3+ncon-ghost.sum(-1); good=u.sum(-1)>=need; A[~good]=np.eye(3+ncon); A+=1e-8*np.eye(3+ncon)
    P=np.linalg.inv(A); c=np.zeros(3+ncon); c[0],c[2]=np.tan(np.radians(gpa)),1
    vv=np.einsum("i,aij,j->a",c,P,c); v=np.where(good&(vv>0)&(vv<1e6),kv*np.sqrt(np.abs(vv)),np.inf)
    if not removal: return v
    Pg=np.einsum("aij,anj->ani",P,G); den=1-w*np.einsum("ani,ani->an",G,Pg)
    bad=(den<1e-9)|(u.sum(-1)<=need)[:,None]
    r=np.where(bad,1e9,kv*np.sqrt(np.abs(vv)[:,None]+np.abs(w*(Pg@c)**2/np.where(bad,1,den))))
    r=np.where(u,r,np.where(use,0.,-1.))          # satellite of a dropped constellation: no effect
    return v,r

def job(a):
    alms,la,lo,tt,seed=a; rng=np.random.default_rng(seed)
    el,vis,L,cid=geometry(alms,la,lo,tt); nc=int(cid.max())+1; f=lambda x:x.reshape((-1,)+x.shape[2:])
    el,vis,L,cid=map(f,(el,vis,L,cid)); n=vis.sum(-1); out={"n":n}
    for q in ("Ifree-600","Ifree-100"): out[q]=solve(el,vis,L,cid,MODELS[q],nc)
    s,c=np.sin(np.radians(100)),np.cos(np.radians(100)); x,y=-L[...,0],-L[...,1]
    az=np.arctan2(x*s+y*c,x*c-y*s); d=np.abs((az-rng.uniform(-np.pi,np.pi,len(n))[:,None]+np.pi)%(2*np.pi)-np.pi)
    D=MODELS["Dfree-600"]
    for p,key in (("random",rng.random(vis.shape)),("cluster",d)):
        rank=np.argsort(np.argsort(np.where(vis,key,9e9),-1),-1)
        out[p]=np.stack([solve(el,vis&(rank>=k),L,cid,D,nc) for k in range(KMAX+1)],1)
    use=vis.copy(); W=[]
    for k in range(KMAX+1):
        v,r=solve(el,use,L,cid,D,nc,True); W.append(v); j=r.argmax(-1); use[np.arange(len(n)),j]=False
    out["worst"]=np.maximum.accumulate(np.stack(W,1),1); out["user"]=np.tile(np.arange(len(la)),len(tt))
    return out

if __name__=="__main__":
    C=constellations(); a,b=np.meshgrid(np.arange(-85,86,5.),np.arange(-180,180,10.),indexing="ij"); la,lo=a.ravel(),b.ravel()
    T=np.arange(0,10*86400,2400.); res={}; t0=time.time()
    with Pool(2) as pool:
        for s in ("GPS-31","Galileo-24","GPS+Galileo","GPS+Galileo+BDS"):
            o=pool.map(job,[(C[s],la,lo,x,i) for i,x in enumerate(np.array_split(T,60))],chunksize=1)
            for k in o[0]: res[f"{s}/{k}"]=np.concatenate([x[k] for x in o]).astype(np.float32)
            print(s,round(time.time()-t0),"s",flush=True)
    np.savez_compressed("results/crossover.npz",lat=la,**res)

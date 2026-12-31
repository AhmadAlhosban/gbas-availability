import numpy as np, itertools
from dfmc_engine import *
import gbas_engine as v1
C=constellations(); rng=np.random.default_rng(1)
lat,lon=rng.uniform(-80,80,12),rng.uniform(-180,180,12); tt=rng.uniform(0,864000,10)
worst=0
for cs in ("GPS-24","GPS+Galileo","GPS+Galileo+BDS"):
  g=geometry(C[cs],lat,lon,tt)
  for name,m in MODELS.items():
    pv,out,vk,s,use=protection(g,m,full=True)
    el,vis,L,cid=g; c0=np.array([np.tan(np.radians(3)),0,1.])
    for t,p in itertools.product(range(10),range(12)):
      def pl(sel):
        cc=cid[t,p][sel]; cl=np.ones((sel.sum(),1)) if m["clocks"]=="single" else (cc[:,None]==np.unique(cc)[None])*1.
        G=np.hstack([L[t,p][sel],cl]); W=1/sigma2(el[t,p][sel],m)
        if G.shape[0]<G.shape[1] or np.linalg.matrix_rank(G)<G.shape[1]: return np.inf
        P=np.linalg.inv(G.T@(W[:,None]*G)); k=np.r_[c0,np.zeros(cl.shape[1])]
        K=m.get("kv",5.847); Kl=m.get("kl",5.847)
        return np.inf if Kl*np.sqrt(P[1,1])>17 else K*np.sqrt(k@P@k)
      a=pl(vis[t,p]); worst=max(worst,abs(a-pv[t,p])/a if np.isfinite(a) else 0); assert np.isfinite(a)==np.isfinite(pv[t,p])
      for n in np.flatnonzero(use[t,p])[:]:
        q=vis[t,p].copy(); q[n]=False; b=pl(q)
        assert np.isfinite(b)==np.isfinite(vk[t,p,n]),(cs,name,b,vk[t,p,n])
        if np.isfinite(b): worst=max(worst,abs(b-vk[t,p,n])/b)
print("max relative difference, downdate vs brute force:",worst)
# agreement with v1 for the legacy model
T=np.arange(0,86400,1800.)
for val,n in ((5.3,2),(2.5,2),(3.3,2)):
  cfg=dict(gsl="F",val=val,lal=17.,ncrit=n,gad="C",aad="B",df=True,mp_div=2,mask=5.,gpa=3.)
  a=v1.availability(C["GPS+Galileo"],lat,lon,T,cfg); _,o=protection(geometry(C["GPS+Galileo"],lat,lon,T),MODELS["Legacy-2006"])
  print(val,a.mean(),(o[2]<=val).mean())
for e in (5,15,30,60,90):
  print(e,{k:np.round([float(x) for x in components(np.array(float(e)),m)]+[float(np.sqrt(sigma2(np.array(float(e)),m)))],3).tolist() for k,m in MODELS.items()})

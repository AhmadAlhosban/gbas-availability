"""Reference-receiver fault case (H1) compared with H0:  python check_h1.py"""
from run_study import *
la,lo=grid();rng=np.random.default_rng(0);la,lo=la[::7],lo[::7];C=constellations()
for s in ("GPS-31","GPS+Galileo"):
    g=geometry(C[s],la,lo,rng.uniform(0,864000,40));el,vis,L,cid=g
    for k in ("SF-100","Dfree-600","Ifree-600","Ifree-100"):
        pv,o,vk,S,use=protection(g,MODELS[k],full=True);c=components(np.where(vis,el,45.),MODELS[k]);S=np.where(use,S,0)
        oth=sum(x**2 for x in c[1:]);sb=np.sqrt((S**2*c[0]**2/3).sum(-1));sh=np.sqrt((S**2*(c[0]**2*4/3+oth)).sum(-1));f=np.isfinite(pv)
        print(s,k,"users",len(la),"max VPL_H1/VPL_H0 = %.3f"%((3*sb+KMD[4]*sh)[f]/pv[f]).max())

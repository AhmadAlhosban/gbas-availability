"""Sensitivity of the GPS+Galileo result to modelling choices (3 days, 600 s)."""
from run_study import *
I,D=MODELS["Ifree-600"],MODELS["Dfree-600"]
def V(**k): return {"Dfree-600":dict(D,**k),"Ifree-600":dict(I,**k)}
cases={"Baseline":(V(),{}),"Multiplier 6.9 (vertical) / 7.0 (lateral)":(V(kv=6.9,kl=7.0),{}),
 "Single receiver-clock state":(V(clocks="single"),{}),"No tropospheric-anomaly term":(V(trop=0.),{}),
 "Two reference receivers":(V(),{"M":2}),"Elevation mask 10 deg":(V(),{"mask":10.}),"Elevation mask 15 deg":(V(),{"mask":15.}),
 "Airborne multipath as AMD-A/2":(V(mp="AMD-A/2"),{})}
if __name__=="__main__":
    C=constellations();la,lo=grid();T=np.arange(0,3*86400,600.);w=np.cos(np.radians(la));w/=w.sum();rows=[]
    with Pool(2) as pool:
        for n,(m,kw) in cases.items():
            for k,r in study(C["GPS+Galileo"],la,lo,T,m,kw,pool).items():
                a=r[2]; g=((a==len(T))*w[:,None]).sum(0)
                rows.append((n,k,VAL[np.argmax(g>=.99)] if g[-1]>=.99 else np.nan,*[100*(a[:,np.argmin(abs(VAL-v))]*w).sum()/len(T) for v in(2.5,3.3,5.3,10)]))
            print(rows[-2:],flush=True)
    pd.DataFrame(rows,columns="case model val99 a2.5 a3.3 a5.3 a10".split()).to_csv("results/sensitivity.csv",index=False)

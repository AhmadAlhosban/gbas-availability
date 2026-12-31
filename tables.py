import numpy as np,pandas as pd
f=np.load("results/global.npz");V=f["VAL"];nt=int(f["nt"]);w=np.cos(np.radians(f["lat"]));w/=w.sum()
VL=(2.5,3.3,5.3,10.);iv=[np.argmin(abs(V-v)) for v in VL];rows=[]
for k in f.files:
    if k.count("/")!=2: continue
    s,m,n=k.split("/");a=f[k];g=((a==nt)*w[:,None]).sum(0);mean=(a*w[:,None]).sum(0)/nt*100
    rows.append([s,m,n]+[mean[i] for i in iv]+[100*g[i] for i in iv]+[V[np.argmax(g>=.99)] if g[-1]>=.99 else np.nan,V[np.argmax(mean>=99.99)] if mean[-1]>=99.99 else np.nan])
d=pd.DataFrame(rows,columns=["set","model","ncrit"]+[f"mean{v}" for v in VL]+[f"area{v}" for v in VL]+["val99","valmean9999"]);d.to_csv("results/global_summary.csv",index=False)
if __name__=="__main__":
    print(d[d.ncrit=="2"].round(3).to_string())
    f=np.load("results/steps.npz");nt=int(f["nt"])
    for k in f.files:
        if k.endswith("/2") and k.startswith("GPS+"):
            a=f[k];g=((a==nt)*w[:,None]).sum(0);m=(a*w[:,None]).sum(0)/nt*100
            print(k,V[np.argmax(g>=.99)],[round(m[i],2) for i in iv])

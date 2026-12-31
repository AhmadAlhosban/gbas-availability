"""Thirty-three airports: supportable VAL, availability and tolerance to satellite loss.   python airports.py"""
import time
from run_study import *; from crossover import solve,job,KMAX
G,N="Documented GBAS site","Major hub without documented GBAS"
A=[("Newark","KEWR",40.69,-74.17,5,G),("Houston","KIAH",29.98,-95.34,30,G),("San Francisco","KSFO",37.62,-122.38,4,G),("Frankfurt","EDDF",50.03,8.57,111,G),("Bremen","EDDW",53.05,8.79,4,G),("Zurich","LSZH",47.46,8.55,432,G),("Malaga","LEMG",36.67,-4.50,16,G),("Tokyo Haneda","RJTT",35.55,139.78,6,G),("Sydney","YSSY",-33.95,151.18,6,G),("Rio de Janeiro","SBGL",-22.81,-43.25,9,G),("Tenerife North","GCXO",28.48,-16.34,632,G),
("Atlanta","KATL",33.64,-84.43,313,N),("Dubai","OMDB",25.25,55.36,19,N),("Dallas/Fort Worth","KDFW",32.90,-97.04,185,N),("Chicago O'Hare","KORD",41.98,-87.90,204,N),("London Heathrow","EGLL",51.47,-0.45,25,N),("Istanbul","LTFM",41.26,28.74,99,N),("Denver","KDEN",39.86,-104.67,1656,N),("Los Angeles","KLAX",33.94,-118.41,38,N),("Paris CDG","LFPG",49.01,2.55,119,N),("Amsterdam","EHAM",52.31,4.76,-3,N),("Delhi","VIDP",28.57,77.10,237,N),("Singapore","WSSS",1.36,103.99,7,N),("Hong Kong","VHHH",22.31,113.91,9,N),("Bangkok","VTBS",13.69,100.75,2,N),("Doha","OTHH",25.27,51.61,4,N),("Jeddah","OEJN",21.68,39.16,15,N),("Amman","OJAI",31.72,35.99,730,N),("Johannesburg","FAOR",-26.14,28.25,1694,N),("Sao Paulo","SBGR",-23.43,-46.47,750,N),("Mexico City","MMMX",19.44,-99.07,2230,N),("Bogota","SKBO",4.70,-74.15,2548,N),("Keflavik","BIKF",63.99,-22.61,52,N)]
if __name__=="__main__":
    C=constellations();la=np.array([a[2] for a in A]);lo=np.array([a[3] for a in A]);T=np.arange(0,10*86400,60.);t0=time.time();rows=[]
    mods={k:MODELS[k] for k in("SF-100","Dfree-600","Ifree-600")}
    with Pool(2) as pool:
        for s in("GPS-31","GPS+Galileo","GPS+Galileo+BDS"):
            r=study(C[s],la,lo,T,mods,{},pool)
            for m in mods:
                x=r[m][2]
                for i,a in enumerate(A):
                    full=x[i]==len(T);rows.append((a[0],a[1],a[5],s,m,VAL[np.argmax(full)] if full[-1] else np.nan,*[100*x[i,np.argmin(abs(VAL-v))]/len(T) for v in(3.3,5.3,10)]))
            print(s,round(time.time()-t0),flush=True)
        pd.DataFrame(rows,columns="airport icao group set model minval a3.3 a5.3 a10".split()).to_csv("results/airports33.csv",index=False)
        kr=[];T2=np.arange(0,10*86400,300.)
        for s in("GPS+Galileo","GPS+Galileo+BDS"):
            o=pool.map(job,[(C[s],la,lo,x,i) for i,x in enumerate(np.array_split(T2,24))],chunksize=1);z={k:np.concatenate([q[k] for q in o]) for k in o[0]}
            for p in("cluster","worst"):
                k=(z[p]<=z["Ifree-600"][:,None]).sum(1)-1
                for i,a in enumerate(A):
                    j=z["user"]==i;kr.append((a[0],a[1],s,p,np.median(z["n"][j]),k[j].min(),np.percentile(k[j],5,method="lower"),np.median(k[j])))
        pd.DataFrame(kr,columns="airport icao set pattern n kmin k05 k50".split()).to_csv("results/airports33_loss.csv",index=False)

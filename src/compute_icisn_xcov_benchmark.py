"""ICISN 2027: PCA vs cross-covariance (xcov) as full methods, each with its own k per direction
(argmax of mean mAP over Flickr-5k and AVE). Run: py -m src.compute_icisn_xcov_benchmark
Writes outputs/paper_metrics/icisn2027/final_pca_vs_xcov_benchmark.csv
"""
import numpy as np, pandas as pd
from src.compute_icisn_final import EMB, KS, OUT, pcs, perm_p, procrustes, rank_metrics
from src.compute_icisn_xcov_test import ranks, boot_ci
anc=np.load(EMB/"anchor_embeddings.npz"); flk=np.load(EMB/"flickr_embeddings.npz"); ave=np.load(EMB/"ave_embeddings.npz")
xt,yt=anc["X_text"].astype(float),anc["Y_text"].astype(float)
xc,yc=xt-xt.mean(0,keepdims=True),yt-yt.mean(0,keepdims=True)
_,vx=pcs(xc);_,vy=pcs(yc);uc,_,vt=np.linalg.svd(xc.T@yc);vc=vt.T
def pca(k):
    w=procrustes(xc@vx[:,:k],yc@vy[:,:k]); return lambda a,i:(a@vx[:,:k]@w,i@vy[:,:k])
def xcv(k): return lambda a,i:(a@uc[:,:k],i@vc[:,:k])
cen=lambda a,b:(a-a.mean(0,keepdims=True),b-b.mean(0,keepdims=True))
D={"Flickr-5k":cen(flk["X_audio"].astype(float),flk["Y_image"].astype(float)),"AVE":cen(ave["X_audio_full"].astype(float),ave["Y_image_mean5"].astype(float))}
F={"pca":pca,"xcov":xcv}
# per-direction k = argmax of mean mAP over both benchmarks
sel={}
for m,f in F.items():
    for d in("a2i","i2a"):
        sc={k:np.mean([rank_metrics(*f(k)(*D[ds]))[f"map_{d}"] for ds in D]) for k in KS}
        sel[(m,d)]=max(sc,key=sc.get)
print(sel)
rows=[]
for ds,(a,i) in D.items():
    R={};K={}
    for m,f in F.items():
        for d,ix in(("a2i",0),("i2a",1)):
            k=sel[(m,d)]; p=f(k)(a,i); R[(m,d)]=rank_metrics(*p); K[(m,d)]=ranks(*p)[ix]
    for d in("a2i","i2a"):
        rp,rx=R[("pca",d)],R[("xcov",d)]
        row=dict(dataset=ds,direction=d,k_pca=sel[("pca",d)],k_xcov=sel[("xcov",d)],
          pca_r1=rp[f"r1_{d}"],xcov_r1=rx[f"r1_{d}"],pca_r5=rp[f"r5_{d}"],xcov_r5=rx[f"r5_{d}"],
          pca_map=rp[f"map_{d}"],xcov_map=rx[f"map_{d}"],d_map=rx[f"map_{d}"]-rp[f"map_{d}"],p_map=perm_p(rp[f"rr_{d}"],rx[f"rr_{d}"]))
        for met,t in(("r1",1),("r5",5)):
            dm,lo,hi=boot_ci(K[("xcov",d)]<=t,K[("pca",d)]<=t); row[f"{met}_ci"]=f"[{lo:.2f},{hi:.2f}]"
        rows.append(row)
df=pd.DataFrame(rows); df.round(4).to_csv(OUT/"final_pca_vs_xcov_benchmark.csv",index=False)
print(df.round(3).to_string())

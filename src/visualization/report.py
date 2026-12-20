import numpy as np
import csv, json, html, base64, statistics as st
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.preprocessing.images import channels

def write_csv(path, rows):
    with path.open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

def analyze(cp,cfg,out,hist):
    host = np.asarray if cp is np else cp.asnumpy
    groups={}
    rows=[]
    trials=[]
    for name in hist:
        ref=None
        for n in [0]+cfg["budgets"]:
            method="TPE" if n else "DP"
            group=[]
            for seed in cfg["seeds"]:
                path=out/"raw"/f"{name}_{method}_{n}_{seed}.json"
                if not path.exists():
                    raise SystemExit(f"Belum lengkap, lanjutkan benchmark untuk {path.name}")
                obj=json.loads(path.read_text())
                r=obj["row"]
                if ref is None:
                    ref=r["variance"]
                gap=ref-r["variance"]
                if gap < -1e-6 or (not n and abs(gap)>1e-6):
                    raise ValueError("Skor tidak konsisten dengan DP")
                r["gap_pct"]=100*max(0,gap)/ref
                r["valid_trials"]=sum(v>=0 for v in obj.get("scores",[]))
                rows.append(r)
                group.append(obj)
                for i,(t,v) in enumerate(zip(obj.get("cuts",[]),obj.get("scores",[])),1):
                    trials.append(dict(channel=name,budget=n,seed=seed,trial=i,
                                       **{f"T{k}":a for k,a in enumerate(t,1)},variance=v))
            groups[name,n]=group
    summary=out/"summary"
    write_csv(summary/"runs.csv",rows)
    write_csv(summary/"trials.csv",trials)
    stats=[]
    plots=[]
    images=channels(cp,cfg["image"])
    for name,h in hist.items():
        fig,axes=plt.subplots(1,2,figsize=(12,4),layout="constrained")
        axes[0].fill_between(range(256),host(h),color="#a9c5cf")
        axes[0].set(xlabel="Intensitas",ylabel="Piksel",title=name+" | DP dan TPE anggaran terbesar")
        axes[1].set(xlabel="Trial",ylabel="Variansi terbaik",title="Median konvergensi")
        for n in [0]+cfg["budgets"]:
            g=groups[name,n]
            rr=[o["row"] for o in g]
            times=[r["ms"] for r in rr]
            med=st.median(times)
            rep=min(rr,key=lambda r:(abs(r["ms"]-med),r["seed"]))
            t=[rep[f"T{i}"] for i in range(1,6)]
            stats.append(dict(**rep,median_ms=med,mean_ms=st.mean(times),
                              sd_ms=st.stdev(times) if len(times)>1 else 0,
                              mean_gap_pct=st.mean(r["gap_pct"] for r in rr),
                              runs=len(rr)))
            if n in (0,max(cfg["budgets"])):
                for j,v in enumerate(t):
                    axes[0].axvline(v,color="#b84d20" if n else "#00685c",
                                    ls="--" if n else "-",label=rep["method"] if j==0 else None)
            if n:
                a=np.array([o["scores"] for o in g])
                curve=np.median(np.maximum.accumulate(a,axis=1),axis=0)
                axes[1].plot(range(1,n+1),curve,label=str(n),alpha=.8)
            else:
                axes[1].axhline(rep["variance"],ls="--",color="black",label="DP")
            labels=cp.zeros_like(images[name])
            for cut in t:
                labels += images[name]>cut
            Image.fromarray(host(labels*51)).save(out/"segmentation"/f"{name}_{n}.png")
        for ax in axes:
            ax.legend(fontsize=8)
        png=out/"figures"/(name+".png")
        fig.savefig(png,dpi=125)
        plt.close(fig)
        plots.append('<img src="data:image/png;base64,'+base64.b64encode(png.read_bytes()).decode()+'">')
    write_csv(summary/"summary.csv",stats)
    meta=json.loads((out/"metadata.json").read_text())
    doc="""<!doctype html><meta charset=utf-8><title>Otsu</title>
    <style>body{max-width:1200px;margin:auto;padding:3%;font:16px/1.5 Segoe UI,sans-serif;color:#17374c}
    table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:7px;text-align:right}
    th{background:#065a59;color:white}tr:nth-child(even){background:#eef5f7}img{width:100%}</style>
    <h1>Multilevel Otsu · DP dan TPE manual</h1>"""
    doc+="<p>"+html.escape(str(meta["environment"]))+"</p>"
    doc+=f"<p>{len(rows)} run, {len(trials)} trial. Lima ambang per kanal. Baris mewakili run terdekat dengan median waktu. Anggaran 0 menandai DP.</p>"
    doc+="<table><tr>"+"".join("<th>"+s+"</th>" for s in ["Kanal","Metode","Trial","Seed","T1 – T5","J","Gap %","ms","Median ms","FLOPs*"])+"</tr>"
    for r in stats:
        cells=[r["channel"],r["method"],r["budget"],r["seed"]," · ".join(str(r[f"T{i}"]) for i in range(1,6)),
               round(r["variance"],5),round(r["gap_pct"],6),round(r["ms"],3),round(r["median_ms"],3),f'{r["flops"]:,}']
        doc+="<tr>"+"".join(f"<td>{v}</td>" for v in cells)+"</tr>"
    doc+="""</table><p>* Model operasi aritmetika array FP64, tanpa RNG, exp, konstanta skalar, operasi integer dan kontrol.
    Waktu diukur dari histogram sampai solusi siap pada perangkat yang dipilih. Mode GPU memakai sinkronisasi CUDA. Gap relatif terhadap DP.
    Histogram dan segmentasi memakai run representatif. Kurva anggaran berbeda dapat bertumpuk karena seed sama.</p>"""
    (out/"report.html").write_text(doc+"".join(plots),encoding="utf8")

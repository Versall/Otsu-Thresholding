import argparse, json, os, shutil
from pathlib import Path
from src.experiments.runner import backend,prepare,benchmark

def main():
    os.chdir(Path(__file__).resolve().parent)
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["doctor","prepare","benchmark","analyze","export","all"])
    p.add_argument("--config",default="configs/default.json")
    p.add_argument("--output")
    p.add_argument("--device", choices=["gpu","cpu"], default="gpu",
                   help="GPU CuPy (default) atau CPU NumPy")
    args=p.parse_args()
    cfg=json.loads(Path(args.config).read_text(encoding="utf-8-sig"))
    if not (cfg["budgets"] and cfg["seeds"] and 2<=cfg["startup"]<min(cfg["budgets"])
            and 0<cfg["gamma"]<1 and cfg["sigma"]>0 and cfg["candidates"]>0
            and all(len(set(cfg[k]))==len(cfg[k]) for k in ["budgets","seeds"])):
        p.error("Periksa parameter konfigurasi")
    suffix = "-cpu" if args.device == "cpu" else ""
    out=Path(args.output or "results/"+Path(args.config).stem+suffix).resolve()
    if args.action=="doctor":
        backend(args.device)
        return
    for sub in ["raw","summary","figures","segmentation"]:
        (out/sub).mkdir(parents=True,exist_ok=True)
    if args.action!="export":
        cp,info=backend(args.device)
        hist=prepare(cp,cfg,out,info)
        if args.action in ["benchmark","all"]:
            benchmark(cp,cfg,out,hist)
        if args.action in ["analyze","all"]:
            from src.visualization.report import analyze
            analyze(cp,cfg,out,hist)
    if args.action in ["export","all"]:
        if not (out/"report.html").is_file():
            p.error("Jalankan analyze terlebih dahulu")
        print(shutil.make_archive(str(out),"zip",out))

if __name__=="__main__":
    main()

import hashlib, json, platform, time, sys
from pathlib import Path
from src.preprocessing.images import channels, histogram
from src.otsu.core import exact, direct
from src.optimizers.tpe import run
from src.metrics.cost import flops

def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)

def gpu():
    try:
        import cupy as cp
        cp.cuda.Device(0).use()
        prop = cp.cuda.runtime.getDeviceProperties(0)
        assert float(cp.arange(4,dtype=cp.float64).sum()) == 6
        info = dict(device=prop["name"].decode(), driver=cp.cuda.runtime.driverGetVersion(),
                    runtime=cp.cuda.runtime.runtimeGetVersion(), cupy=cp.__version__,
                    python=sys.version, system=platform.platform())
        print(info, flush=True)
        return cp, info
    except Exception as e:
        raise SystemExit(f"CUDA tidak siap. Periksa nvidia-smi dan uv sync --locked. Tidak ada fallback CPU. {e}")

def prepare(cp, cfg, out, info):
    src = Path(cfg["image"])
    digest = hashlib.sha256(src.read_bytes()).hexdigest()
    files = [Path("main.py"), Path("uv.lock"), *sorted(Path("src").rglob("*.py"))]
    code = hashlib.sha256(b"".join(p.read_bytes() for p in files)).hexdigest()
    meta = dict(config=cfg, sha256=digest, environment=info, code=code)
    file = out/"metadata.json"
    if file.exists() and json.loads(file.read_text()) != meta:
        raise SystemExit("Konfigurasi, kode, gambar atau perangkat berubah. Gunakan --output baru.")
    save(file, meta)
    images = channels(cp,src)
    hist = {name:histogram(cp,img) for name,img in images.items()}
    save(out/"histograms.json",{name:h.get().tolist() for name,h in hist.items()})
    return hist

def benchmark(cp, cfg, out, hist):
    sync = cp.cuda.get_current_stream().synchronize
    jobs = [0]+cfg["budgets"]
    total = len(jobs)*len(hist)*len(cfg["seeds"])
    idx = 0
    # Warm up both paths outside the timer.
    first = next(iter(hist.values()))
    exact(cp,first)
    run(cp,first,cfg,0,cfg["startup"]+3)
    sync()
    for i,seed in enumerate(cfg["seeds"]):
        for name,h in hist.items():
            for n in (jobs if i%2==0 else jobs[::-1]):
                idx += 1
                method = "TPE" if n else "DP"
                path = out/"raw"/f"{name}_{method}_{n}_{seed}.json"
                if path.exists():
                    continue
                print(f"[{idx}/{total}] {path.stem}", flush=True)
                sync()
                start = time.perf_counter_ns()
                result = run(cp,h,cfg,seed,n) if n else exact(cp,h)
                sync()
                ms = (time.perf_counter_ns()-start)/1e6
                t, value = result[:2]
                j = float(value)
                if j < 0 or abs(direct(cp,h,t)-j)>1e-6:
                    raise RuntimeError(f"Solusi tidak valid pada {path.stem}")
                cost = flops(method,n,cfg["startup"],cfg["candidates"])
                row = dict(channel=name,method=method,seed=seed,budget=n,ms=ms,
                           variance=j,**{f"T{k}":int(v) for k,v in enumerate(t.get(),1)},
                           **cost,flops=cost["prep"]+cost["objective"]+cost["search"])
                obj = dict(row=row)
                if n:
                    obj["cuts"]=result[2].get().tolist()
                    obj["scores"]=result[3].get().tolist()
                save(path,obj)
    print("Benchmark selesai",flush=True)

import hashlib, json, platform, time, sys
from pathlib import Path
from src.images import channels, histogram
from src.core import exact, direct
from src.tpe import run
from src.cost import flops

def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)

def backend(device):
    if device == "cpu":
        import numpy as np
        info = dict(backend="cpu", device=platform.processor() or platform.machine(),
                    numpy=np.__version__, python=sys.version, system=platform.platform())
        print(info, flush=True)
        return np, info
    try:
        import cupy as cp
        cp.cuda.Device(0).use()
        prop = cp.cuda.runtime.getDeviceProperties(0)
        assert float(cp.arange(4,dtype=cp.float64).sum()) == 6
        info = dict(backend="gpu", device=prop["name"].decode(), driver=cp.cuda.runtime.driverGetVersion(),
                    runtime=cp.cuda.runtime.runtimeGetVersion(), cupy=cp.__version__,
                    python=sys.version, system=platform.platform())
        print(info, flush=True)
        return cp, info
    except Exception as e:
        raise SystemExit(f"CUDA tidak siap. Periksa nvidia-smi dan uv sync --locked. Untuk CPU gunakan --device cpu. {e}")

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
    save(out/"histograms.json",{name:h.tolist() for name,h in hist.items()})
    return hist

def solve(cp, h, cfg, seed, budget):
    if budget:
        return run(cp, h, cfg, seed, budget)
    return exact(cp, h)


def warmup(cp, hist, cfg):
    first = next(iter(hist.values()))
    exact(cp, first)
    run(cp, first, cfg, 0, cfg["startup"] + 3)


def benchmark(cp, cfg, out, hist):
    is_cpu = cp.__name__ == "numpy"
    sync = (lambda: None) if is_cpu else cp.cuda.get_current_stream().synchronize
    jobs = [0]+cfg["budgets"]
    total = len(jobs)*len(hist)*len(cfg["seeds"])
    idx = 0
    warmup(cp, hist, cfg)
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
                result = solve(cp, h, cfg, seed, n)
                sync()
                ms = (time.perf_counter_ns()-start)/1e6
                t, value = result[:2]
                j = float(value)
                if j < 0 or abs(direct(cp,h,t)-j)>1e-6:
                    raise RuntimeError(f"Solusi tidak valid pada {path.stem}")
                cost = flops(method,n,cfg["startup"],cfg["candidates"])
                row = dict(device="cpu" if is_cpu else "gpu",channel=name,method=method,seed=seed,budget=n,ms=ms,
                           variance=j,**{f"T{k}":int(v) for k,v in enumerate(t.tolist(),1)},
                           **cost,flops=cost["prep"]+cost["objective"]+cost["search"])
                obj = dict(row=row)
                if n:
                    obj["cuts"]=result[2].tolist()
                    obj["scores"]=result[3].tolist()
                save(path,obj)
    print("Benchmark selesai",flush=True)

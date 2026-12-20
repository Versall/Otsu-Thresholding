"""Replay existing Otsu runs separately from timing. No CUDA import on CPU."""
import argparse
import csv
import json
import threading
import tracemalloc
from contextlib import nullcontext
from pathlib import Path

import psutil
from src.experiments.runner import backend
from src.otsu.core import exact
from src.optimizers.tpe import run


def measure(cp, solve):
    proc = psutil.Process()
    gpu = cp.__name__ == "cupy"
    pool = cp.cuda.MemoryPool() if gpu else None
    stream = cp.cuda.get_current_stream() if gpu else None
    done = threading.Event()
    readings = [0, 0]

    def sample():
        rss = proc.memory_info().rss
        readings[0] = max(readings[0], rss)
        readings[1] += 1

    def monitor():
        while not done.wait(.001):
            sample()

    with (cp.cuda.using_allocator(pool.malloc) if gpu else nullcontext()):
        if gpu:
            stream.synchronize()
        start = proc.memory_info().rss
        readings[0] = start
        worker = threading.Thread(target=monitor, daemon=True)
        worker.start()
        tracemalloc.start()
        try:
            result = solve()
            if gpu:
                stream.synchronize()
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
            done.set()
            worker.join()
        sample()
        data = dict(rss_start_bytes=start, rss_sample_peak_bytes=readings[0],
                    rss_delta_bytes=readings[0]-start, samples=readings[1]+1,
                    traced_peak_bytes=peak,
                    gpu_pool_reserved_bytes=pool.total_bytes() if gpu else "")
        return result, data


def replay(root, dest):
    meta = json.loads((root/"metadata.json").read_text(encoding="utf8"))
    cfg = meta["config"]
    cp, info = backend(meta["environment"]["backend"])
    hist = {k:cp.asarray(v) for k,v in json.loads((root/"histograms.json").read_text()).items()}
    with (root/"summary/runs.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    expected = {(c,n,s) for c in hist for n in [0,*cfg["budgets"]] for s in cfg["seeds"]}
    if len(rows)!=len(expected) or expected!={(r["channel"],int(r["budget"]),int(r["seed"])) for r in rows}:
        raise ValueError("Data run tidak lengkap")
    dest.mkdir(parents=True,exist_ok=True)
    env_file = dest/"environment.json"
    env = dict(replay=info,source=meta)
    tmp = dest/"memory_runs.partial"
    previous = []
    if tmp.exists() and tmp.stat().st_size:
        if json.loads(env_file.read_text()) != env:
            raise ValueError("Lingkungan atau sumber berubah")
        with tmp.open(encoding="utf-8-sig") as f:
            previous = list(csv.DictReader(f))
        if len(previous)>len(rows) or any(None in r.values() or any(r[k]!=v for k,v in rows[i].items()) for i,r in enumerate(previous)):
            raise ValueError("Data parsial berbeda")
    env_file.write_text(json.dumps(env,indent=2))
    first = next(iter(hist.values()))
    exact(cp,first)
    run(cp,first,cfg,0,cfg["startup"]+3)
    tmp = dest/"memory_runs.partial"
    with tmp.open("a", newline="",encoding="utf-8-sig") as f:
        for i,r in enumerate(rows[len(previous):],len(previous)):
            h = hist[r["channel"]]
            n,seed = int(r["budget"]),int(r["seed"])
            result, data = measure(cp, lambda: run(cp,h,cfg,seed,n) if n else exact(cp,h))
            if result[0].tolist()!=[int(r[f"T{k}"]) for k in range(1,6)] or abs(float(result[1])-float(r["variance"]))>1e-6:
                raise ValueError(f"Solusi replay berbeda pada run {i+1}")
            del result
            record = {**r, **data}
            if i == len(previous):
                writer = csv.DictWriter(f,fieldnames=record)
                if not previous:
                    writer.writeheader()
            writer.writerow(record)
            f.flush()
            if (i+1)%10==0:
                print(i+1,len(rows),flush=True)
    tmp.replace(dest/"memory_runs.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source",type=Path,nargs="?",default=Path("results/default-cpu"))
    parser.add_argument("--report-only",action="store_true")
    args=parser.parse_args()
    dest=args.source.parent/(args.source.name+"-memory")
    if not args.report_only:
        replay(args.source,dest)
    from memory_report import report
    report(dest)

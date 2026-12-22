"""Build standalone HTML and per-channel CSV without importing CUDA."""
import csv
import html
import json
import statistics as st

MIB = 1024**2


def summarize(rows, channel):
    first=rows[0]
    def median(key):
        return st.median(float(r[key]) for r in rows)
    return dict(channel=channel,method=first["method"],budget=int(first["budget"]),
                runs=len(rows),median_ms=median("ms"),flops=int(first["flops"]),
                mean_gap_pct=st.mean(float(r["gap_pct"]) for r in rows),
                traced_median_mib=median("traced_peak_bytes")/MIB,
                traced_max_mib=max(int(r["traced_peak_bytes"]) for r in rows)/MIB,
                rss_start_mib=median("rss_start_bytes")/MIB,
                rss_peak_mib=median("rss_sample_peak_bytes")/MIB,
                rss_delta_mib=median("rss_delta_bytes")/MIB,
                gpu_reserved_mib=median("gpu_pool_reserved_bytes")/MIB if first["device"]=="gpu" else "")


def plot(dest, groups, labels):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    colors = ["#c66930"] + ["#087e78"]*(len(groups)-1)
    for ax, key, title in zip(axes, ["traced_median_mib","rss_peak_mib"],
                              ["Alokasi puncak terlacak", "RSS puncak proses (sampel)"]):
        values = [g[key] for g in groups]
        bars = ax.barh(labels, values, color=colors, height=.62)
        ax.set_xlim(0, max(values)*1.27)
        ax.invert_yaxis()
        ax.bar_label(bars, labels=[f"{v:.3f}".replace(".",",") for v in values], padding=5)
        ax.set_title(title,loc="left",weight="bold",pad=12,color="#193849")
        ax.set_xlabel("Median (MiB)")
        ax.spines[["top","right","left"]].set_visible(False)
        ax.tick_params(axis="y",length=0)
        ax.grid(axis="x",alpha=.18)
        ax.set_axisbelow(True)
    fig.suptitle(f"Multilevel Otsu  /  {groups[0]['runs']} run per konfigurasi",fontsize=14)
    fig.savefig(dest/"memory.png",dpi=160)
    plt.close(fig)


def report(dest):
    with (dest/"memory_runs.csv").open(encoding="utf-8-sig") as f:
        rows=list(csv.DictReader(f))
    env=json.loads((dest/"environment.json").read_text())
    budgets=sorted({int(r["budget"]) for r in rows})
    channels=list(dict.fromkeys(r["channel"] for r in rows))
    stats=[summarize([r for r in rows if (c=="All" or r["channel"]==c)
                      and int(r["budget"])==n],c) for c in ["All",*channels] for n in budgets]
    with (dest/"memory_summary.csv").open("w",newline="",encoding="utf-8-sig") as f:
        writer=csv.DictWriter(f,fieldnames=stats[0])
        writer.writeheader()
        writer.writerows(stats)
    overall=stats[:len(budgets)]
    base,last=overall[0],overall[-1]
    def label(r):
        return "DP" if not r["budget"] else f'TPE {r["budget"]:,}'.replace(",",".")
    plot(dest,overall,[label(r) for r in overall])
    import base64
    import pandas as pd
    image = base64.b64encode((dest/"memory.png").read_bytes()).decode()
    device = html.escape(env["replay"]["device"])
    body = f"""<!doctype html><meta charset="utf-8"><title>Memori Otsu</title>
    <style>body{{font:16px/1.5 Segoe UI;color:#193849;margin:4%}}img{{max-width:100%}}
    table{{border-collapse:collapse;font-size:14px}}td,th{{padding:6px}}tr:nth-child(even){{background:#eef5f7}}</style>
    <h1>Memori Multilevel Otsu</h1><p>{device} · {len(rows)} run</p>
    <img src="data:image/png;base64,{image}" alt="Median alokasi dan RSS">
    <p>Alokasi puncak {label(last)} mencapai {last['traced_median_mib']/base['traced_median_mib']:.3f} kali DP.
    Memori dalam MiB. Alokasi terlacak dan RAM proses (RSS) saling tumpang tindih.
    Sampel RSS sekitar 1 ms dapat melewatkan puncak singkat. Cadangan GPU mencakup cache pool CuPy.
    Waktu dan FLOPs berasal dari benchmark awal. Memori diukur terpisah dari histogram.</p>"""
    for channel, group in pd.DataFrame(stats).groupby("channel", sort=False):
        body += f"<h2>{html.escape(channel)}</h2>"
        body += group.drop(columns="channel").to_html(index=False, border=0, float_format="{:.4f}".format)
    (dest/"memory.html").write_text(body, encoding="utf8")
    print(dest/"memory.html")

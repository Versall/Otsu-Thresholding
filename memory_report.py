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
    def fmt(v):
        return f"{v:.3f}".replace(".",",") if v!="" else "—"
    def table(group,keys):
        head="<tr><th>Metode</th>"+"".join(f"<th>{v}</th>" for v in keys.values())+"</tr>"
        body="".join("<tr><td>"+label(r)+"</td>"+"".join(f"<td>{(str(r[k]) if k=="flops" else fmt(r[k]))}</td>" for k in keys)+"</tr>" for r in group)
        return "<table>"+head+body+"</table>"
    keys=dict(traced_median_mib="Alokasi puncak",traced_max_mib="Maks. alokasi",
              rss_start_mib="RSS awal",rss_peak_mib="RSS puncak",rss_delta_mib="Δ RSS")
    gpu=env["replay"]["backend"]=="gpu"
    if gpu:
        keys["gpu_reserved_mib"]="Cadangan GPU"
    top=max(r["traced_median_mib"] for r in overall)
    bars="".join(f'<div class="bar"><span>{label(r)}</span><div><i style="width:{100*r["traced_median_mib"]/top:.2f}%"></i></div><b>{fmt(r["traced_median_mib"])} MiB</b></div>' for r in overall)
    ratio=last["traced_median_mib"]/base["traced_median_mib"]
    body=f"""<!DOCTYPE html><html lang="id"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Memori Multilevel Otsu</title><style>
    body{{font:16px/1.55 Segoe UI,Arial;color:#193849;max-width:1000px;padding:3%;margin:auto}}
    h1{{font-size:34px;line-height:1.2}} h2,b{{color:#006960}}small{{color:#486475}}
    table{{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}}
    td,th{{text-align:right;padding:8px}}td:first-child,th:first-child{{text-align:left}}
    th{{color:white;background:#143950}}tr:nth-child(odd){{background:#edf5f6}}
    .bar{{display:grid;grid-template-columns:90px 1fr 98px;gap:10px;margin:8px 0}}
    i{{display:block;background:#00877d;height:18px;border-radius:2px}}
    .bar:first-child i{{background:#d27327}}section{{overflow:auto;break-inside:avoid}}
    @media print{{th{{color:black}}body{{font-size:12px}}*{{print-color-adjust:exact}}}}
    </style><b>UAS · SISTEM KONTROL ROBOTIKA LANJUT</b>
    <h1>Penggunaan memori pencarian lima ambang</h1>
    <small>{html.escape(env["source"]["config"]["image"])} · {len(rows)} run · {html.escape(env["replay"]["device"])} · {env["replay"]["backend"].upper()}</small>
    <p>Median alokasi puncak yang terlacak pada host untuk {label(last)} mencapai
    <b>{fmt(last["traced_median_mib"])} MiB</b> atau {fmt(ratio)} kali nilai DP.
    Semua ambang dan skor dari pengukuran ulang sesuai dengan hasil sumber dalam toleransi 10⁻⁶ untuk skor.</p>
    <h2>Median alokasi puncak pada host</h2><section>{bars}</section>
    <h2>Ringkasan seluruh kanal (MiB)</h2><section>{table(overall,keys)}</section>
    <p>Setiap baris merangkum {base["runs"]} run. Semua kolom memakai median kecuali maksimum alokasi.
    Δ RSS dihitung per run sebelum diambil mediannya. Satu MiB setara 1.048.576 byte.</p>
    <h2>Waktu, operasi dan kualitas solusi</h2>
    <section>{table(overall,dict(median_ms="Median ms",flops="FLOPs per run",mean_gap_pct="Rerata selisih J (%)"))}</section>
    <p>Nilai J adalah variansi antarkelas. Selisih diukur terhadap optimum DP untuk kanal yang sama.</p>
    <h2>Mengapa kebutuhan memori berbeda?</h2>
    <p>DP memakai tabel interval dan transisi berukuran 257 × 257. Satu tabel FP64 membutuhkan sekitar 0,504 MiB.
    TPE membentuk array sementara 5 × 255 × 255 untuk menghitung distribusi Parzen, sekitar 2,481 MiB per array FP64.
    Buffer riwayat lima ambang int64 dan satu skor FP64 membutuhkan 48 byte per trial.
    Array sementara dipakai bergantian, sehingga jumlah operasi dapat meningkat jauh lebih cepat daripada kapasitas memori puncak.</p>
    <h2>Cakupan pengukuran</h2>
    <p>Pengukuran mengulang pencarian dari histogram tersimpan setelah pemanasan. Pembacaan gambar, segmentasi, validasi, ekspor dan pembuatan grafik di luar cakupan.
    Waktu dan FLOPs di CSV berasal dari eksperimen awal. Pengukuran memori dijalankan terpisah.</p>
    <p>tracemalloc merekam alokasi baru Python dan buffer NumPy yang terdaftar selama pencarian, termasuk sebagian biaya pemantauan.
    RSS adalah RAM fisik seluruh proses termasuk interpreter, pustaka dan cache. psutil mengambil sampel dengan jeda target 1 ms, sehingga puncak singkat bisa terlewat.
    Kedua metrik saling tumpang tindih dan tidak dijumlahkan.</p>"""
    if gpu:
        body+="<p>Cadangan GPU adalah ukuran pool CuPy khusus per run pada akhir eksekusi, termasuk blok cache. Angka ini tidak mencakup konteks CUDA atau alokasi di luar pool dan tidak menunjukkan puncak VRAM aktif.</p>"
    for c in channels:
        body+=f"<section><h2>{html.escape(c)} (MiB)</h2>"+table([r for r in stats if r["channel"]==c],keys)+"</section>"
    (dest/"memory.html").write_text(body+"</html>",encoding="utf8")
    print(dest/"memory.html")

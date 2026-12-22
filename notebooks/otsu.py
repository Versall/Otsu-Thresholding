import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import pandas as pd
    import io
    import json
    import sys
    import time
    from pathlib import Path
    import marimo as mo
    import numpy as np
    from matplotlib.figure import Figure
    from PIL import Image

    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from src.core import exact
    from src.tpe import run
    from src.images import channels

    cfg = json.loads((root / "configs/default.json").read_text(encoding="utf-8-sig"))
    images = channels(np, root / cfg["image"])
    return Figure, Image, cfg, exact, images, io, mo, np, pd, root, run, time


@app.cell
def _(images, mo):
    page = mo.ui.radio(["Eksplorasi", "Animasi", "Hasil"], value="Eksplorasi", inline=True)
    channel = mo.ui.dropdown(list(images), value="Gray", label="Kanal")
    mo.vstack([mo.md("# Multilevel Otsu"), mo.hstack([page, channel], justify="start")])
    return channel, page


@app.cell
def _(Figure, channel, exact, images, mo, np, page, pd):
    mo.stop(page.value != "Eksplorasi")
    selected = images[channel.value]
    hist = np.bincount(selected.ravel(), minlength=256)
    optimum, _ = exact(np, hist)
    _fig = Figure(figsize=(10, 3), layout="constrained")
    _left, _right = _fig.subplots(1, 2)
    preview = np.stack([images[k][::6, ::6] for k in ("Red","Green","Blue")], axis=-1)
    _left.imshow(preview)
    _left.axis("off")
    for _name, _im in images.items():
        _right.plot(np.bincount(_im.ravel(), minlength=256), color=_name.lower(), label=_name)
    _right.legend()
    _right.set(xlabel="Intensitas", ylabel="Piksel")
    _stats = [dict(kanal=k, min=v.min(), max=v.max(), mean=v.mean(), sd=v.std(), piksel=v.size)
              for k,v in images.items()]
    sliders = mo.ui.array([mo.ui.slider(0, 254, value=int(t), label=f"T{i}", show_value=True)
                           for i,t in enumerate(optimum,1)])
    compare = mo.ui.run_button(label="Hitung scikit-image (lambat)")
    mo.vstack([_fig, pd.DataFrame(_stats).round(2),
               mo.md("### Atur lima ambang · " + channel.value),
               mo.hstack([sliders, compare], align="start")])
    return compare, hist, optimum, preview, selected, sliders


@app.cell
def _(Figure, hist, mo, np, optimum, pd, preview, selected, sliders):
    from src.core import prefix, score
    _cuts = np.array(sliders.value)
    mo.stop(np.any(np.diff(_cuts)<=0), mo.md("Urutkan ambang agar T1 < T2 < T3 < T4 < T5."))
    _stats = prefix(np,hist)
    _j = float(score(np,_stats,_cuts))
    mo.stop(_j < 0, mo.md("Ada kelas kosong. Geser salah satu ambang."))
    _best = float(score(np,_stats,optimum))
    _edges = [0,*(_cuts+1),256]
    _labels = np.digitize(selected[::6,::6],_cuts,right=True)
    _fig = Figure(figsize=(10,6),layout="constrained")
    _axes = _fig.subplots(3,3)
    _a,_b,_c = _axes[0]
    _a.imshow(selected[::6,::6],cmap="gray")
    _b.imshow(_labels,cmap="viridis",vmin=0,vmax=5)
    _c.fill_between(range(256),hist,color="#aac7d3")
    for _t in _cuts:
        _c.axvline(_t,color="#006d66")
    _rows = []
    for _i,_ax in enumerate(_axes[1:].flat):
        _lo,_hi = _edges[_i:_i+2]
        _count = hist[_lo:_hi].sum()
        _ax.imshow(np.where((_labels==_i)[:,:,None],preview,0))
        _ax.set_title(f"Kelas {_i} · {_lo}–{_hi-1}")
        _ax.axis("off")
        _rows.append(dict(kelas=_i,piksel=_count,persen=round(100*_count/selected.size,2)))
    mo.vstack([mo.md(f"**J = {_j:.4f}** · Selisih dari DP {100*(_best-_j)/_best:.4f}% · Ambang DP {optimum.tolist()}"),
               _fig,pd.DataFrame(_rows)])
    return


@app.cell
def _(compare, mo, selected):
    mo.stop(not compare.value)
    from skimage.filters import threshold_multiotsu
    mo.md(f"Ambang scikit-image **{threshold_multiotsu(selected, classes=6).tolist()}**")
    return


@app.cell
def _(cfg, mo, page):
    mo.stop(page.value != "Animasi")
    mode = mo.ui.radio(["DP", "TPE"], value="DP", inline=True, label="Metode")
    budget = mo.ui.dropdown([str(n) for n in cfg["budgets"]], value=str(cfg["budgets"][0]), label="Trial TPE")
    seed = mo.ui.dropdown([str(n) for n in cfg["seeds"]], value=str(cfg["seeds"][0]), label="Seed")
    speed = mo.ui.slider(1, 10, value=4, label="Kecepatan", show_value=True)
    start = mo.ui.run_button(label="Mulai / ulangi")
    mo.vstack([
        mo.md("# Lima ambang Otsu\nDP mencari pembagian optimal untuk setiap jumlah kelas. TPE mencoba lima ambang sekaligus dan mempertahankan skor tertinggi."),
        mo.hstack([mode, budget, seed], justify="start", wrap=True),
        mo.hstack([speed, start], justify="start"),
    ])
    return budget, mode, seed, speed, start


@app.cell
def _(Figure, Image, budget, cfg, channel, exact, images, io, mo, mode, np, run, seed, speed, start, time):
    _image = images[channel.value]
    _hist = np.bincount(_image.ravel(), minlength=256)
    _preview = np.asarray(Image.fromarray(_image).resize((320, round(320*_image.shape[0]/_image.shape[1]))))
    _dp = mode.value == "DP"
    _total = 6 if _dp else int(budget.value)
    _fig = Figure(figsize=(9, 4.3), layout="constrained")
    _ax, _view = _fig.subplots(1, 2, width_ratios=[1.85, 1])
    _ax.fill_between(np.arange(256), _hist, color="#c8dbe4")
    _ax.set(xlim=(0,255), xlabel="Intensitas", ylabel="Jumlah piksel", title="Histogram · "+channel.value)
    _view.axis("off")
    _view.set_title("Segmentasi terbaik")
    _seg = _view.imshow(_preview, cmap="viridis", vmin=0, vmax=255)
    _lines = [_ax.axvline(-1, color=color, ls=style, lw=1.6)
              for color, style in [("#cc661d","--"),("#007566","-")] for _ in range(5)]

    def _draw(step, cuts, score, trial=()):
        for line, x in zip(_lines, list(trial)+[-1]*(5-len(trial))+list(cuts)+[-1]*(5-len(cuts))):
            line.set_xdata([x,x])
        _seg.set_data(np.digitize(_preview, cuts, right=True)*255/len(cuts))
        title = f"DP · {step} kelas" if _dp else f"TPE · Trial {step} / {_total}"
        text = " · ".join(map(str,cuts))
        buffer = io.BytesIO()
        _fig.savefig(buffer, format="png", dpi=100)
        mo.output.replace(mo.vstack([
            mo.md(f"### {title}  \n**Ambang terbaik** {text}  \n**Variansi antarkelas** {score:,.4f}"),
            mo.image(buffer.getvalue(), width="100%"),
            mo.md("Hijau menunjukkan ambang terbaik. " + ("" if _dp else "Garis jingga putus-putus menunjukkan kandidat terbaru.")),
        ]))

    def _stage(k, cuts, score):
        _draw(k, cuts, score)
        if k < 6:
            time.sleep(4 / speed.value)

    def _trial(n, cuts, scores):
        if n != _total and n != 1 and n % max(1, _total//60):
            return
        best = scores.argmax()
        if scores[best] >= 0:
            _draw(n, cuts[best], scores[best], cuts[-1])
            if n < _total:
                time.sleep(0.3 / speed.value)

    mo.stop(not start.value, mo.md("Pilih kanal dan metode, lalu tekan **Mulai / ulangi**."))
    if _dp:
        _result = exact(np, _hist, update=_stage)
    else:
        _result = run(np, _hist, cfg, int(seed.value), _total, update=_trial)
        if _result[1] < 0:
            mo.output.replace(mo.md("Belum ada kandidat valid. Coba seed lain."))
    return


@app.cell
def _(mo, page, root):
    mo.stop(page.value != "Hasil")
    folders = {p.parent.name:p.parent for p in (root/"results").glob("*/report.html")}
    mo.stop(not folders, mo.md("Belum ada hasil. Jalankan main.py lalu buka kembali halaman ini."))
    pick = mo.ui.dropdown(sorted(folders), value=max(folders,key=lambda k: (folders[k]/"report.html").stat().st_mtime), label="Eksperimen")
    pick
    return folders, pick


@app.cell
def _(channel, folders, mo, pd, pick):
    _out = folders[pick.value]
    _mem = _out.with_name(_out.name+"-memory")
    _rows = pd.read_csv(_out/"summary/summary.csv")
    _name = channel.value
    _views = [mo.md("### "+_name), mo.ui.table(_rows[_rows.channel==_name]),
              mo.image(src=(_out/"figures"/f"{_name}.png").read_bytes()),
              mo.download(data=(_out/"report.html").read_bytes(),filename="report.html",label="Unduh laporan")]
    if (_mem/"memory.html").exists():
        _data = pd.read_csv(_mem/"memory_summary.csv")
        _views.extend([mo.md("### Memori (MiB)"),mo.ui.table(_data[_data.channel==_name]),
                       mo.download(data=(_mem/"memory.html").read_bytes(),filename="memory.html",label="Unduh analisis memori")])
    mo.vstack(_views)
    return


if __name__ == "__main__":
    app.run()

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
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
    return Figure, Image, cfg, exact, images, io, mo, np, run, time


@app.cell
def _(cfg, images, mo):
    channel = mo.ui.dropdown(list(images), value="Gray", label="Kanal")
    mode = mo.ui.radio(["DP", "TPE"], value="DP", inline=True, label="Metode")
    budget = mo.ui.dropdown([str(n) for n in cfg["budgets"]], value=str(cfg["budgets"][0]), label="Trial TPE")
    seed = mo.ui.dropdown([str(n) for n in cfg["seeds"]], value=str(cfg["seeds"][0]), label="Seed")
    speed = mo.ui.slider(1, 10, value=4, label="Kecepatan", show_value=True)
    start = mo.ui.run_button(label="Mulai / ulangi")
    mo.vstack([
        mo.md("# Lima ambang Otsu\nDP mencari pembagian optimal untuk setiap jumlah kelas. TPE mencoba lima ambang sekaligus dan mempertahankan skor tertinggi."),
        mo.hstack([channel, mode, budget, seed], justify="start", wrap=True),
        mo.hstack([speed, start], justify="start"),
    ])
    return budget, channel, mode, seed, speed, start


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


if __name__ == "__main__":
    app.run()

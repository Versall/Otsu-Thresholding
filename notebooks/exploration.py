import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    from pathlib import Path
    import cv2
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from skimage.filters import threshold_multiotsu

    path = Path(__file__).resolve().parents[1] / "data/input/Coki.jpg"
    rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    mo.vstack([mo.md(f"# {path.name} · {rgb.shape[1]} × {rgb.shape[0]}"), mo.image(rgb)])
    return gray, mo, np, pd, plt, rgb, threshold_multiotsu


@app.cell
def _(gray, mo, np, pd, plt, rgb):
    _fig, _axes = plt.subplots(4, 2, figsize=(10, 11), layout="constrained")
    _stats = []
    for _name, _im, (_a, _b) in zip(["red","green","blue","gray"], [*rgb.transpose(2,0,1), gray], _axes):
        _h = np.bincount(_im.ravel(), minlength=256)
        _a.imshow(_im, cmap="gray", vmin=0, vmax=255)
        _a.set_title(_name)
        _a.axis("off")
        _b.fill_between(range(256), _h, color=_name)
        _stats.append(dict(kanal=_name, min=_im.min(), max=_im.max(), mean=_im.mean(),
                           sd=_im.std(), piksel=_h.sum(), valid=_h.sum()==_im.size))
    mo.vstack([_fig, pd.DataFrame(_stats)])
    return


@app.cell
def _(mo):
    calculate = mo.ui.run_button(label="Hitung enam kelas grayscale dengan scikit-image")
    calculate
    return (calculate,)


@app.cell
def _(calculate, gray, mo, np, pd, plt, rgb, threshold_multiotsu):
    mo.stop(not calculate.value)
    _t = threshold_multiotsu(gray, classes=6)
    _labels = np.digitize(gray, _t, right=True)
    _bounds = [-1, *_t.tolist(), 255]
    _fig, _axes = plt.subplots(3, 3, figsize=(11, 10), layout="constrained")
    _a, _b, _c = _axes[0]
    _a.imshow(gray, cmap="gray")
    _b.imshow(_labels, cmap="viridis")
    _c.plot(np.bincount(gray.ravel(), minlength=256))
    for _x in _t:
        _c.axvline(_x, color="red")
    _rows = []
    for _i, _ax in enumerate(_axes[1:].flat):
        _mask = _labels == _i
        _ax.imshow(np.where(_mask[:,:,None], rgb, 0))
        _ax.set_title(f"Kelas {_i}")
        _ax.axis("off")
        _rows.append(dict(kelas=_i, min=_bounds[_i]+1, max=_bounds[_i+1],
                          piksel=_mask.sum(), persen=100*_mask.mean()))
    mo.vstack([mo.md(f"**Ambang** {_t.tolist()}"), _fig, pd.DataFrame(_rows)])
    return


if __name__ == "__main__":
    app.run()

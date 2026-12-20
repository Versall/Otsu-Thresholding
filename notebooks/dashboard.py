import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full")

@app.cell
def _():
    import marimo as mo
    from pathlib import Path
    import csv
    root = Path(__file__).resolve().parents[1]/"results"
    options = sorted(p.parent.name for p in root.glob("*/report.html"))
    if not options:
        raise RuntimeError("Jalankan main.py all terlebih dahulu")
    pick = mo.ui.dropdown(options, value=options[0], label="Eksperimen")
    pick
    return csv, mo, pick, root

@app.cell
def _(csv, mo, pick, root):
    _out = root/pick.value
    with (_out/"summary/summary.csv").open(encoding="utf-8-sig") as _f:
        _rows = list(csv.DictReader(_f))
    mo.vstack([
        mo.md("# Multilevel Otsu · DP dan TPE"),
        mo.ui.table(_rows),
        mo.tabs({_p.stem: mo.image(src=_p.read_bytes()) for _p in sorted((_out/"figures").glob("*.png"))}),
        mo.download(data=(_out/"report.html").read_bytes(), filename="report.html", label="Unduh laporan"),
    ])
    return

if __name__ == "__main__":
    app.run()


import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import cv2
    import matplotlib.pyplot as plt
    import pandas as pd
    import sys

    from pathlib import Path
    from skimage.filters import threshold_multiotsu


    return Path, cv2, mo, np, pd, plt, sys, threshold_multiotsu


@app.cell
def _(cv2, mo, np, pd, sys):
    mo.md(f"""
    ## Environment Information

    | Dependency | Version |
    |---|---|
    | Python | {sys.version.split()[0]} |
    | Marimo | {mo.__version__} |
    | NumPy | {np.__version__} |
    | OpenCV | {cv2.__version__} |
    | Pandas | {pd.__version__} |

    **Environment ready!**
    """)


@app.cell
def _(Path):
    IMAGE_PATH = Path(__file__).resolve().parents[1] / "data" / "input" / "Coki.jpg"
    return (IMAGE_PATH,)


@app.cell
def _(IMAGE_PATH, cv2):
    if not IMAGE_PATH.is_file():
        raise FileNotFoundError(f"Image not found: {IMAGE_PATH}")

    image_bgr = cv2.imread(str(IMAGE_PATH), cv2.IMREAD_COLOR)

    if image_bgr is None:
        raise ValueError("Failed to load image")

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    return (image_rgb,)


@app.cell
def _(image_rgb, plt):
    fig_original, ax_original = plt.subplots(figsize=(8, 5))

    ax_original.imshow(image_rgb)
    ax_original.set_title("Original RGB Image")
    ax_original.axis("off")

    fig_original


@app.cell
def _(IMAGE_PATH, image_rgb, mo):
    height, width, channels = image_rgb.shape

    mo.md(f"""
    ## Image Information

    | Parameter | Value |
    |---|---|
    | Filename | {IMAGE_PATH.name} |
    | Width | {width} pixels |
    | Height | {height} pixels |
    | Channels | {channels} |
    | Shape | {image_rgb.shape} |
    | Data type | {image_rgb.dtype} |
    | Minimum intensity | {image_rgb.min()} |
    | Maximum intensity | {image_rgb.max()} |
    | Total pixels | {height * width:,} |
    """)
    return channels, height, width


@app.cell
def _(image_rgb):
    red_channel = image_rgb[:, :, 0]
    green_channel = image_rgb[:, :, 1]
    blue_channel = image_rgb[:, :, 2]
    return blue_channel, green_channel, red_channel


@app.cell
def _(blue_channel, green_channel, image_rgb, plt, red_channel):
    fig_channels, axes_channels = plt.subplots(
        1, 4, figsize=(16, 5)
    )

    axes_channels[0].imshow(image_rgb)
    axes_channels[0].set_title("Original RGB")

    axes_channels[1].imshow(
        red_channel, cmap="Reds", vmin=0, vmax=255
    )
    axes_channels[1].set_title("Red Channel")

    axes_channels[2].imshow(
        green_channel, cmap="Greens", vmin=0, vmax=255
    )
    axes_channels[2].set_title("Green Channel")

    axes_channels[3].imshow(
        blue_channel, cmap="Blues", vmin=0, vmax=255
    )
    axes_channels[3].set_title("Blue Channel")

    for ax_channel in axes_channels:
        ax_channel.axis("off")

    fig_channels.tight_layout()
    fig_channels


@app.cell
def _(blue_channel, green_channel, np, red_channel):
    hist_red = np.bincount(
        red_channel.ravel(), minlength=256
    )

    hist_green = np.bincount(
        green_channel.ravel(), minlength=256
    )

    hist_blue = np.bincount(
        blue_channel.ravel(), minlength=256
    )

    intensity = np.arange(256)
    return hist_blue, hist_green, hist_red, intensity


@app.cell
def _(hist_blue, hist_green, hist_red, intensity, plt):
    fig_hist, ax_hist = plt.subplots(figsize=(12, 5))

    ax_hist.plot(intensity, hist_red, color="red", label="Red")
    ax_hist.plot(intensity, hist_green, color="green", label="Green")
    ax_hist.plot(intensity, hist_blue, color="blue", label="Blue")

    ax_hist.set_title("RGB Intensity Histogram")
    ax_hist.set_xlabel("Pixel Intensity")
    ax_hist.set_ylabel("Pixel Frequency")
    ax_hist.set_xlim(0, 255)
    ax_hist.legend()
    ax_hist.grid(alpha=0.2)

    fig_hist.tight_layout()
    fig_hist


@app.cell
def _(hist_blue, hist_green, hist_red, intensity, plt):
    fig_individual, axes_individual = plt.subplots(
        1, 3, figsize=(15, 4)
    )

    histogram_data = [
        (hist_red, "red", "Red"),
        (hist_green, "green", "Green"),
        (hist_blue, "blue", "Blue")
    ]

    for ax_individual, (histogram, color, name) in zip(
        axes_individual, histogram_data
    ):
        ax_individual.bar(
            intensity, histogram, color=color, width=1
        )
        ax_individual.set_title(f"{name} Histogram")
        ax_individual.set_xlabel("Intensity")
        ax_individual.set_ylabel("Frequency")
        ax_individual.set_xlim(0, 255)

    fig_individual.tight_layout()
    fig_individual


@app.cell
def _(blue_channel, green_channel, mo, np, pd, red_channel):
    channel_data = {
        "Red": red_channel,
        "Green": green_channel,
        "Blue": blue_channel
    }

    statistics = pd.DataFrame([
        {
            "Channel": name,
            "Min": channel.min(),
            "Max": channel.max(),
            "Mean": channel.mean(),
            "Median": np.median(channel),
            "Std": channel.std(),
            "Variance": channel.var(),
            "Unique Intensity": np.unique(channel).size
        }
        for name, channel in channel_data.items()
    ])

    mo.ui.table(statistics.round(3))


@app.cell
def _(
    channels,
    height,
    hist_blue,
    hist_green,
    hist_red,
    image_rgb,
    mo,
    np,
    pd,
    width,
):
    validation = {
        "RGB format": image_rgb.ndim == 3 and channels == 3,
        "8-bit image": image_rgb.dtype == np.uint8,
        "Red histogram": hist_red.sum() == height * width,
        "Green histogram": hist_green.sum() == height * width,
        "Blue histogram": hist_blue.sum() == height * width,
        "Red histogram bins": len(hist_red) == 256,
        "Green histogram bins": len(hist_green) == 256,
        "Blue histogram bins": len(hist_blue) == 256
    }

    validation_df = pd.DataFrame([
        {
            "Validation": key,
            "Status": "PASS" if value else "FAIL"
        }
        for key, value in validation.items()
    ])

    mo.vstack([
        mo.ui.table(validation_df),
        mo.callout(
            "RGB image preparation completed."
            if all(validation.values())
            else "Data validation failed.",
            kind="success" if all(validation.values()) else "danger"
        )
    ])


@app.cell
def _(cv2, image_rgb):
    image_gray = cv2.cvtColor(
        image_rgb, cv2.COLOR_RGB2GRAY
    )
    return (image_gray,)


@app.cell
def _(image_gray, plt):
    fig_gray, ax_gray = plt.subplots(figsize=(8, 5))

    ax_gray.imshow(
        image_gray, cmap="gray", vmin=0, vmax=255
    )
    ax_gray.set_title("Grayscale Image")
    ax_gray.axis("off")

    fig_gray.tight_layout()
    fig_gray


@app.cell
def _(image_gray, np):
    hist_gray = np.bincount(
        image_gray.ravel(), minlength=256
    )

    gray_intensity = np.arange(256)
    return gray_intensity, hist_gray


@app.cell
def _(gray_intensity, hist_gray, plt):
    fig_hist_gray, ax_hist_gray = plt.subplots(figsize=(12, 5))

    ax_hist_gray.bar(
        gray_intensity,
        hist_gray,
        color="gray",
        width=1
    )

    ax_hist_gray.set_title("Grayscale Intensity Histogram")
    ax_hist_gray.set_xlabel("Pixel Intensity")
    ax_hist_gray.set_ylabel("Pixel Frequency")
    ax_hist_gray.set_xlim(0, 255)
    ax_hist_gray.grid(alpha=0.2)

    fig_hist_gray.tight_layout()
    fig_hist_gray


@app.cell
def _(gray_intensity, hist_blue, hist_gray, hist_green, hist_red, plt):
    fig_comparison, axes_comparison = plt.subplots(
        2, 2, figsize=(14, 8)
    )

    hist_comparison_data = [
        (hist_red, "red", "Red"),
        (hist_green, "green", "Green"),
        (hist_blue, "blue", "Blue"),
        (hist_gray, "gray", "Grayscale")
    ]

    for _ax, (_hist, _color, _name) in zip(
        axes_comparison.ravel(),
        hist_comparison_data
    ):
        _ax.bar(
            gray_intensity,
            _hist,
            color=_color,
            width=1
        )

        _ax.set_title(f"{_name} Histogram")
        _ax.set_xlabel("Pixel Intensity")
        _ax.set_ylabel("Frequency")
        _ax.set_xlim(0, 255)
        _ax.grid(alpha=0.2)

    fig_comparison.tight_layout()
    fig_comparison


@app.cell
def _(image_gray, threshold_multiotsu):
    n_classes = 6

    otsu_thresholds = threshold_multiotsu(
        image_gray,
        classes=n_classes
    )

    print("Number of classes:", n_classes)
    print("Threshold values:", otsu_thresholds)
    return n_classes, otsu_thresholds


@app.cell
def _(image_gray, np, otsu_thresholds):
    otsu_segmented = np.digitize(
        image_gray,
        bins=otsu_thresholds,
        right=True
    )
    return (otsu_segmented,)


@app.cell
def _(image_gray, image_rgb, otsu_segmented, plt):
    fig_otsu, axes_otsu = plt.subplots(
        1, 3, figsize=(18, 5)
    )

    axes_otsu[0].imshow(image_rgb)
    axes_otsu[0].set_title("Original RGB")

    axes_otsu[1].imshow(
        image_gray, cmap="gray", vmin=0, vmax=255
    )
    axes_otsu[1].set_title("Grayscale")

    axes_otsu[2].imshow(
        otsu_segmented,
        cmap="viridis",
        vmin=0,
        vmax=5
    )
    axes_otsu[2].set_title("Multi-Otsu: 6 Classes")

    for _ax in axes_otsu:
        _ax.axis("off")

    fig_otsu.tight_layout()
    fig_otsu


@app.cell
def _(gray_intensity, hist_gray, otsu_thresholds, plt):
    fig_multiotsu, ax_multiotsu = plt.subplots(
        figsize=(12, 5)
    )

    ax_multiotsu.bar(
        gray_intensity,
        hist_gray,
        color="gray",
        width=1
    )

    for _i, _threshold in enumerate(otsu_thresholds):
        ax_multiotsu.axvline(
            _threshold,
            color="red",
            linestyle="--",
            label=f"T{_i+1} = {_threshold}"
        )

    ax_multiotsu.set_title("Multi-Otsu Histogram: 6 Classes")
    ax_multiotsu.set_xlabel("Pixel Intensity")
    ax_multiotsu.set_ylabel("Pixel Frequency")
    ax_multiotsu.set_xlim(0, 255)
    ax_multiotsu.legend()
    ax_multiotsu.grid(alpha=0.2)

    fig_multiotsu.tight_layout()
    fig_multiotsu


@app.cell
def _(image_rgb, np, otsu_segmented, plt):
    fig_classes, axes_classes = plt.subplots(
        2, 3, figsize=(15, 10)
    )

    for _class_id, _ax in enumerate(axes_classes.ravel()):

        _mask = otsu_segmented == _class_id

        _masked_rgb = np.where(
            _mask[:, :, None],
            image_rgb,
            0
        )

        _ax.imshow(_masked_rgb)
        _ax.set_title(f"Class {_class_id + 1}")
        _ax.axis("off")

    fig_classes.tight_layout()
    fig_classes


@app.cell
def _(mo, n_classes, np, otsu_segmented, otsu_thresholds, pd):
    otsu_bounds = np.concatenate([
        [-1],
        otsu_thresholds,
        [255]
    ])

    otsu_class_stats = pd.DataFrame([
        {
            "Class": _i + 1,
            "Min intensity": otsu_bounds[_i] + 1,
            "Max intensity": otsu_bounds[_i + 1],
            "Pixel count": np.sum(otsu_segmented == _i),
            "Percentage (%)": (
                np.mean(otsu_segmented == _i) * 100
            )
        }
        for _i in range(n_classes)
    ])

    mo.ui.table(otsu_class_stats.round(3))


if __name__ == "__main__":
    app.run()


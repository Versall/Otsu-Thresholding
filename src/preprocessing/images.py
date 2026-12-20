from PIL import Image
import numpy as np

def channels(cp, path):
    with Image.open(path) as im:
        rgb = cp.asarray(np.asarray(im.convert("RGB")))
    r, g, b = (rgb[:, :, i] for i in range(3))
    # Integer BT.601 weights used by OpenCV RGB2GRAY.
    gray = ((9798*r.astype(cp.int32) + 19235*g.astype(cp.int32)
             + 3735*b.astype(cp.int32) + 16384) >> 15).astype(cp.uint8)
    return dict(Red=r, Green=g, Blue=b, Gray=gray)

def histogram(cp, image):
    h = cp.bincount(image.ravel().astype(cp.int32), minlength=256)
    if int(cp.count_nonzero(h)) < 6:
        raise ValueError("Kanal membutuhkan minimal 6 intensitas unik")
    return h

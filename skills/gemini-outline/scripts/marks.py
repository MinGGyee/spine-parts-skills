"""Finds the four-point star that Gemini prints near the lower right corner of a generated picture. Reads only."""
import glob, os, sys
import cv2, numpy as np
from PIL import Image


def star(r):
    n = int(np.ceil(r)) + 2; y, x = np.mgrid[-n:n + 1:.25, -n:n + 1:.25]; s = (np.sqrt(np.abs(x) / r) + np.sqrt(np.abs(y) / r) < 1).astype(np.float32); s = cv2.GaussianBlur(s, (0, 0), 1.5)
    return cv2.resize(s, (2 * n + 1, 2 * n + 1), interpolation=cv2.INTER_AREA)


def find(im, was=None):
    """-> (kind, match -1..1, x, y, radius); kind: floating / on art / unsure / none. was: the picture before Gemini, makes marks on art easier to see"""
    h, w = im.shape[:2]; m = .12 * np.sqrt(w * h); r = max(1.5, .036 * np.sqrt(w * h)); a = im[..., 3].astype(np.float32); y0, x0 = h - m, w - m
    pre = np.dstack([im[..., :3] * (a[..., None] / 255), a]).astype(np.float32); white = pre.min(2) if a[max(0, int(y0 - r)):int(y0 + r) + 1, max(0, int(x0 - r)):int(x0 + r) + 1].mean() < 60 else im[..., :3].min(2).astype(np.float32)
    if was is not None:
        b = (was[..., :3] * (was[..., 3:] / 255.)).min(2).astype(np.float32); both = (was[..., 3] > 200) & (a > 200)
        if both[max(0, int(y0 - r)):int(y0 + r) + 1, max(0, int(x0 - r)):int(x0 + r) + 1].mean() > .5: white = np.where(both, pre.min(2) - b, 0)
    best = (-1, 0, 0, r)
    for q in (r, r * 1.25):
        t = star(q); n = t.shape[0] // 2; P = cv2.copyMakeBorder(white, n + 4, n + 4, n + 4, n + 4, cv2.BORDER_REPLICATE)
        for y in range(int(y0) - 3, int(y0) + 5):
            for x in range(int(x0) - 3, int(x0) + 5):
                c = P[y + 4:y + 4 + 2 * n + 1, x + 4:x + 4 + 2 * n + 1]
                if c.shape == t.shape and c.std() > 1.5: best = max(best, (float(np.corrcoef(c.ravel(), t.ravel())[0, 1]), x, y, q))
    s, x, y, q = best; k = max(1, int(q)); near = a[max(0, y - k):y + k + 1, max(0, x - k):x + k + 1]; ring = np.sqrt((np.arange(h)[:, None] - y) ** 2 + (np.arange(w)[None] - x) ** 2)
    out = a[(ring > q + 1.5) & (ring < q + 4)]; clear = near.size and out.size and 15 < near.max() < 130 and np.median(out) < 10
    return ("floating" if clear and s > .45 else "on art" if s > .62 else "unsure" if clear or s > .42 else "none", round(s, 2), x, y, q)


def mask(im):
    k, _, x, y, q = find(im); m = np.zeros(im.shape[:2], np.uint8)
    if k != "none": cv2.circle(m, (x, y), int(np.ceil(q)) + 2, 1, -1)
    return m > 0


if __name__ == "__main__":
    R = {}
    L = lambda f: np.array(Image.open(f).convert("RGBA"))
    for f in sorted(glob.glob(sys.argv[1] + "/*.png")): k, s, *_ = find(L(f), L(os.path.join(sys.argv[2], os.path.basename(f))) if len(sys.argv) > 2 else None); R.setdefault(k, []).append(f"{os.path.basename(f)[:-4]}({s})")
    for k in ("floating", "on art", "unsure", "none"): print(k, len(R.get(k, [])), " ".join(R.get(k, [])))

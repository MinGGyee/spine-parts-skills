"""Remove visible borders from an already separated PSD: slivers, outline bleed from the part in front,
background-coloured fringe, stair-stepped edges, and the seam between original and painted-in areas.
Pure image processing: no AI call, no quota. The input file is never changed."""
import argparse, os, sys
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
from psd_tools import PSDImage

def korean_font(size):
    """Windows, macOS and Linux fonts that can write Korean; the plain built-in font when there is none."""
    for f in ("C:/Windows/Fonts/malgun.ttf", "/System/Library/Fonts/AppleSDGothicNeo.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"):
        try: return ImageFont.truetype(f, size)
        except OSError: pass
    return ImageFont.load_default()


def wr(p, im): cv2.imencode(os.path.splitext(p)[1], im)[1].tofile(p)
def ell(r): return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)
def dil(m, r): return cv2.dilate(m.astype(np.uint8), ell(r)) > 0
def depth(m): return cv2.distanceTransform(np.pad(m.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
def dist(a, b): return np.sqrt(((a - b) ** 2).sum(-1))
def lum(c): return c @ np.array([.114, .587, .299])


def near(img, m, sig=1.5):
    """For every pixel, the smoothed colour of the closest pixel of set m, and the distance to it."""
    if not m.any(): return np.zeros(img.shape), np.full(m.shape, 1e6)
    w = cv2.GaussianBlur(m.astype(np.float64), (0, 0), sig); c = cv2.GaussianBlur(img * m[..., None].astype(np.float64), (0, 0), sig) / np.maximum(w, 1e-6)[..., None]
    d, ix = cv2.distanceTransformWithLabels((~m).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL); lut = np.zeros((ix.max() + 1, 3)); lut[ix[m]] = c[m]
    return lut[ix], d


def add_layer(psd, im, name, top, left):
    """Store real transparency. psd_tools' create_pixel_layer would turn it into a layer mask over black."""
    from psd_tools.api.layers import PixelLayer
    from psd_tools.constants import Compression
    rec, data = PixelLayer._build_layer_record_and_channels(im.convert("RGBA"), name, left, top, Compression.RLE, version=psd._record.header.version)
    l = PixelLayer(psd, rec, data)
    if l not in list(psd): psd.append(l)


def load(path, use_all):
    p = PSDImage.open(path); W, H = p.size; out = []
    for l in p.descendants():
        if l.is_group() or not l.width or not l.height or not (use_all or l.is_visible()): continue
        q = l.topil()
        if q is None: continue
        c = Image.new("RGBA", (W, H)); c.paste(q.convert("RGBA"), (l.left, l.top)); a = cv2.cvtColor(np.asarray(c), cv2.COLOR_RGBA2BGRA).copy()
        if l.has_mask() and not l.mask.disabled and l.mask.width and l.mask.height:
            k = np.full((H, W), l.mask.background_color, np.uint8); t = Image.fromarray(k); t.paste(l.mask.topil().convert("L"), (l.mask.left, l.mask.top)); a[..., 3] = (a[..., 3].astype(int) * np.asarray(t) // 255).astype(np.uint8)
        a[..., 3] = (a[..., 3].astype(int) * l.opacity // 255).astype(np.uint8); a[a[..., 3] == 0] = 0
        if (a[..., 3] > 127).any() and not (l.name.lower() == "background" and (a[..., 3] == 255).all()): out.append([l.name, a])
    return out, (W, H)


def comp(Ls, bg=(150, 175, 150)):
    o = np.zeros(Ls[0].shape[:2] + (3,)); o[:] = bg
    for L in Ls: q = L[..., 3:] / 255.; o = o * (1 - q) + L[..., :3] * q
    return o


def owner(Ls, t=127):
    o = np.zeros(Ls[0].shape[:2], np.int32)
    for i, L in enumerate(Ls, 1): o[L[..., 3] > t] = i
    return o


def crumbs(own, n):
    """Give thin slivers and tiny detached bits to the neighbouring part."""
    moved = 0
    for i in range(1, n + 1):
        m = own == i
        if m.sum() < 60: continue
        body = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, ell(2)); c, l, st, _ = cv2.connectedComponentsWithStats(body)
        for k in range(1, c):
            if st[k, 4] < .01 * m.sum(): body[l == k] = 0
        if not body.any(): continue
        far = cv2.distanceTransform(1 - body, cv2.DIST_L2, 5); c, l = cv2.connectedComponents((m & (body == 0)).astype(np.uint8))
        for k in range(1, c):
            q = l == k; o = own[dil(q, 1) & ~q]; o = o[(o > 0) & (o != i)]
            if far[q].max() > 5 and len(o) > 2: own[q] = np.bincount(o).argmax(); moved += int(q.sum())
    return own, moved


def smooth(m, r=2): return cv2.morphologyEx(np.pad(m.astype(np.uint8), 4), cv2.MORPH_OPEN, ell(r))[4:-4, 4:-4] > 0


def recut(I, own, n, r=4):
    """Put each border on the outer side of the drawn outline: outline goes to the part in front, flat colour to the part behind."""
    edge = np.zeros(own.shape, bool)
    for dx, dy in ((1, 0), (0, 1)):
        d = (own != np.roll(own, (dy, dx), (0, 1))) & (own > 0) & (np.roll(own, (dy, dx), (0, 1)) > 0); edge |= d | np.roll(d, (-dy, -dx), (0, 1))
    new = own.copy(); toF = toB = 0; D = [None] + [depth(own == i) for i in range(1, n + 1)]
    for b in range(1, n + 1):
        B = own == b
        if B.sum() < 60: continue
        Cb, db = near(I, B & (D[b] > r + 1))
        for f in np.unique(own[dil(B, 1) & (own > b)]):
            F = own == f; O, df = near(I, F & (D[f] <= r)); Cf, _ = near(I, F & (D[f] > r + 1)); s = dil(edge & B & dil(F, 1), r)
            up = B & s & (df <= r) & (db < 3 * r) & (dist(I, Cb) > 30) & (lum(I) < lum(Cb) - 15) & (dist(I, O) < dist(I, Cb))
            dn = F & s & (depth(~B) <= r) & (db < 3 * r) & (dist(I, Cb) < 16) & (dist(O, Cb) > 40) & (dist(Cf, Cb) > 30)
            up &= smooth(F | up); dn &= smooth(B | dn)   # an outline that merely crosses the border would leave a spike
            new[up] = f; new[dn] = b; toF += int(up.sum()); toB += int(dn.sum())
    for i in np.unique(new[new != own]):   # drop single stray pixels made by the re-cut
        c, l, st, _ = cv2.connectedComponentsWithStats((new == i).astype(np.uint8), connectivity=4)
        for k in range(1, c):
            q = l == k
            if st[k, 4] < 6: new[q] = own[q]
    return new, toF, toB


def peel(I, T, bg, most=10):
    """Remove a wide leftover band of a plain light background: only background-coloured pixels reachable from outside."""
    out = T <= 127; start = out.copy(); like = (dist(I, bg) < 22) & ~out
    for _ in range(most): out |= dil(out, 1) & like
    gone = out & ~start; T = T.copy(); T[gone] = 0; return T, int(gone.sum())


def edge_colour(I, T):
    S = T > 127; q = I[S & (depth(S) <= 1.5)]; return np.median(q[lum(q) >= np.percentile(lum(q), 90)], axis=0)


def fringe(I, A, bg):
    """Take the old background colour out of the outer edge of the whole character."""
    S = A > 127; d = depth(S); ring = S & (d <= 2.5); inn, _ = near(I, S & (d > 2.5) & (d <= 5), 1.0)
    out1 = S & (d <= 1.5); q = I[out1]
    if bg is None: bg = np.median(q[lum(q) >= np.percentile(lum(q), 90)], axis=0)
    v = inn - bg; a = ((I - bg) * v).sum(-1) / np.maximum((v * v).sum(-1), 1); a = np.clip(a, 0, 1)
    k = ring & (dist(inn, bg) > 60) & (a < .92) & (lum(I) > lum(inn) + 8)
    J = I.copy(); J[k] = inn[k]; B = A.astype(float).copy(); B[k] *= a[k]
    soft = (A > 0) & ~S; J[soft] = near(J, S & ~k if (S & ~k).any() else S, 1.0)[0][soft]   # half-transparent pixels keep their alpha, not the background tint
    return J, B, int(k.sum()), bg


def blend(L, V, H, made, keep, r=4):
    """Match painted area H to original area V inside one layer and repair the narrow strip where they meet. made: hidden pixels that hold no real painting."""
    C = L[..., :3].astype(float); a = L[..., 3] > 127; H = H & a; seam = H & dil(V, 1)
    if seam.sum() < 6: return L, 0., 0
    line = L[..., :3][keep].copy(); dv, dh = depth(V), depth(H); cv, xv = near(C, V & (dv > r), 2.5); ch, xh = near(C, H & (dh > r), 2.5); gap = cv - ch; ok = seam & (xv < 3 * r) & (xh < 3 * r) & (np.abs(gap).max(-1) < 48)
    shift = 0.
    if ok.sum() > 5:   # spread the colour difference measured on the border over the painted area, fading with distance
        w = ok.astype(np.float64); sg = 12.; num = cv2.GaussianBlur(gap * w[..., None], (0, 0), sg); den = cv2.GaussianBlur(w, (0, 0), sg); g = num / np.maximum(den, 1e-9)[..., None]
        ref, _ = near(g, seam & (den > 1e-3), 1.0) if (seam & (den > 1e-3)).any() else (np.zeros_like(C), None); med = np.median(gap[ok], axis=0); reach = np.clip(xdist(V) / 60., 0, 1)[..., None]
        off = ref * (1 - reach) + med * reach; dark = np.clip((lum(C) - 35) / 45., .15, 1)[..., None]; C[H] = np.clip(C + off * dark, 0, 255)[H]; shift = float(np.abs(gap[ok]).mean()); ch = ch + off
    strip = a & ((H & (xdist(V) <= 1.5)) | (V & (xdist(H) <= 1.5))); M = (strip | (made & H & (xdist(V) <= 7))) & ~keep; v, good = along(C, a, M)
    n = good & (made[M] | (dist(v, C[M]) > 5)); y, x = np.where(M); C[y[n], x[n]] = v[n]; n = int(n.sum())
    L = L.copy(); L[..., :3] = np.clip(C, 0, 255); L[..., :3][keep] = line; return L, shift, n


def inked(C, a, t=18):
    """Drawn lines: pixels clearly darker than their surroundings. Outside the part counts as light."""
    g = np.where(a, lum(C), 255).astype(np.float32); h = cv2.morphologyEx(g, cv2.MORPH_CLOSE, ell(4)) - g; h[~a] = 0; return h > t


def comps(m, least=2):
    c, l, st, ce = cv2.connectedComponentsWithStats(m.astype(np.uint8)); return [(l == k, st[k, 4], ce[k]) for k in range(1, c) if st[k, 4] >= least]


def solid(L):
    """Pixels that hold real painting: half-transparent ones count only on the outer edge, inside the part they are cracks."""
    a = L[..., 3] > 0; shape = cv2.morphologyEx(np.pad(a.astype(np.uint8), 6), cv2.MORPH_CLOSE, ell(2))[6:-6, 6:-6] > 0
    return (L[..., 3] > 200) | (a & (depth(shape) <= 3))


def bring_back(N, L, was, V, I, share):
    """A drawn line lying on the border that the painted area carries on at both ends belongs to this part too: copy it back."""
    a = N[..., 3] > 127; fill = (L[..., 3] > 127) & ~was; got = np.zeros(a.shape, bool)
    if not V.any(): return N, got
    N = N.copy(); la = L[..., 3] > 127; D0 = inked(L[..., :3].astype(float), la); D1 = inked(N[..., :3].astype(float), a); F = smooth(D0, 1) & fill & (depth(la) > 5)
    for q, _, _ in comps(smooth(D0, 1) & was & a & (xdist(fill) <= 6) & ~smooth(D1, 1), 6):
        ends = [c for _, _, c in comps(dil(q, 4) & F, 3)]; y, x = np.where(q); size = max(np.ptp(y), np.ptp(x))
        if len(ends) > 1 and max(np.hypot(*(p - o)) for p in ends for o in ends) > .5 * size: got |= dil(q, 2) & was & a
    shape = cv2.morphologyEx(np.pad(a.astype(np.uint8), 8), cv2.MORPH_CLOSE, ell(3))[8:-8, 8:-8] > 0
    rim = share & was & ~V & (depth(shape) <= 6) & (xdist(fill) > 8); got |= rim & smooth(V | rim, 1) & (xdist(V) <= 5)   # an outline shared with the part in front: both keep it, or this part ends without a line
    N[got, :3] = I[got]; N[got, 3] = np.maximum(N[got, 3], 255); return N, got


def along(C, a, M, reach=14, dirs=24):
    """Fill M by joining the two sides along the direction in which they match best, so drawn lines run straight through."""
    y, x = np.where(M); ok = a & ~M; h, w = a.shape; S = cv2.GaussianBlur(C, (0, 0), .7); best = np.full(len(y), 1e9); out = C[M].copy()
    if not len(y): return out, best < 1
    def at(im, yy, xx): return im[np.clip(np.rint(yy), 0, h - 1).astype(int), np.clip(np.rint(xx), 0, w - 1).astype(int)]
    for t in np.arange(dirs) * np.pi / dirs:
        dy, dx = np.sin(t), np.cos(t); hit = []
        for sg in (1, -1):
            r = np.full(len(y), np.inf)
            for k in range(1, reach + 1):
                n = np.isinf(r); r[n & at(ok, y + sg * k * dy, x + sg * k * dx)] = k
            hit.append(r)
        p, q = hit; g = np.isfinite(p) & np.isfinite(q)
        if not g.any(): continue
        P, Q = np.where(g, p, 0), np.where(g, q, 0); cost = 4.0 * (P + Q)
        for o in (-1.5, 0, 1.5): cost = cost + dist(at(S, y + P * dy + o * dx, x + P * dx - o * dy), at(S, y - Q * dy + o * dx, x - Q * dx - o * dy)) / 3
        b = g & (cost < best); c1, c2 = at(C, y + P * dy, x + P * dx), at(C, y - Q * dy, x - Q * dx); v = (c1 * Q[:, None] + c2 * P[:, None]) / np.maximum(P + Q, 1)[:, None]; out[b] = v[b]; best[b] = cost[b]
    return out, best < 1e9


def xdist(m): return cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5)


def shave(N, V, under, had, r=2):
    """Cut hair-like leftovers off the hidden part of a layer and close pinholes; visible pixels (V) stay."""
    a = N[..., 3] > 0; body = cv2.morphologyEx(np.pad(a.astype(np.uint8), 4), cv2.MORPH_OPEN, ell(r))[4:-4, 4:-4] > 0; hair = a & ~V & ~body
    c, l, st, _ = cv2.connectedComponentsWithStats((a & ~hair).astype(np.uint8)); big = st[1:, 4].max() if c > 1 else 0
    for k in range(1, c):
        q = l == k
        if st[k, 4] < .01 * big and not (q & V).any(): hair |= q
    N = N.copy(); N[hair] = 0; a = N[..., 3] > 0; c, l, st, _ = cv2.connectedComponentsWithStats((~a).astype(np.uint8), connectivity=4); hole = np.zeros(a.shape, bool)
    for k in range(1, c):
        if st[k, 4] <= 40 or (st[k, 4] <= 600 and had[l == k].mean() > .5): hole |= l == k   # tiny, or filled in the source layer
    hole &= under
    if hole.any(): N[hole, :3] = near(N[..., :3].astype(float), a & (N[..., 3] > 200), 1.0)[0][hole]; N[hole, 3] = 255
    return N


def clean(Ls, bg=None):
    n = len(Ls); I0 = comp(Ls, (0, 0, 0)); T = np.zeros(I0.shape[:2])
    for L in Ls: T = np.maximum(T, L[..., 3])
    I = np.where((T > 0)[..., None], I0 / np.maximum(T / 255., 1e-3)[..., None], 0).clip(0, 255); own0 = owner(Ls); g = bg if bg is not None else edge_colour(I, T); wide = 0
    if bg is not None or lum(g) > 235:
        T, wide = peel(I, T, g); bg = g; own0[T <= 127] = 0
    S = own0 > 0; own, mv = crumbs(own0.copy(), n); own, tf, tb = recut(I, own, n, 4 if n <= 12 else 3); own, m2 = crumbs(own, n); mv += m2; J, TA, fr, bgc = fringe(I, T, bg)
    print(f"slivers moved: {mv} px | outline bleed given to the front part: {tf} px, flat colour given back: {tb} px | background fringe removed: {fr} px, wide background band removed: {wide} px (background colour BGR {np.round(bgc).astype(int).tolist()})")
    own_all = own.copy(); soft = (T > 0) & ~S
    if soft.any():
        _, ix = cv2.distanceTransformWithLabels((own == 0).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL); lut = np.zeros(ix.max() + 1, np.int32); lut[ix[own > 0]] = own[own > 0]; own_all[soft] = lut[ix][soft]
    out = []
    for i, L in enumerate(Ls, 1):   # rebuild: visible pixels from the picture, hidden ones from the layer or a short extension
        V = own_all == i; N = np.zeros_like(L); real = solid(L); hid = real & (T > 0) & (own_all > i) & (own0 != i); N[hid] = L[hid]; vis = V & (own > 0)
        if vis.any():
            cut = (own_all > i) & (N[..., 3] < 255); ext, d = near(J, vis & (depth(vis) > 1.5) if (depth(vis) > 1.5).any() else vis, 1.0); near_v = xdist(vis); k = cut & (near_v <= 5) & ((own0 == i) | (near_v <= 1.5)); N[k, :3] = ext[k]; N[k, 3] = 255
        N[V, :3] = J[V]; N[V, 3] = TA[V]; N = shave(N, V, own_all > i, L[..., 3] > 0); N, bk = bring_back(N, L, own0 == i, vis, I, n <= 12); H = (N[..., 3] > 127) & (own_all > i); made = H & ~(real & (own0 != i)) & ~bk; N, sh, ln = blend(N, vis, H, made, bk | (dil(bk, 2) & vis))
        if sh or ln: print(f"  {i:2d} seam: colour gap {sh:.1f}, pixels repaired along the border {ln}, line pixels brought back {int(bk.sum())}")
        out.append(N)
    under = np.zeros(I.shape); ua = np.zeros(S.shape)   # soften inner edges against what lies beneath, keeping the picture the same
    for i, N in enumerate(out, 1):
        V = own == i; e = V & (depth(V) <= 1.2) & (ua > .98)
        if e.any():
            cov = np.clip(cv2.GaussianBlur(V.astype(np.float64), (0, 0), .8), .35, 1); O, _ = near(J, V & ~e if (V & ~e).any() else V, .8); v = O - under; pr = np.clip(((J - under) * v).sum(-1) / np.maximum((v * v).sum(-1), 1), .35, 1); a = np.where(dist(O, under) > 40, pr, cov)
            F = (J - (1 - a)[..., None] * under) / a[..., None]; bad = ((F < -4) | (F > 259)).any(-1); a[bad] = 1; F[bad] = J[bad]; N[e, :3] = np.clip(F[e], 0, 255); N[e, 3] = a[e] * 255
        q = N[..., 3:] / 255.; under = under * (1 - q) + N[..., :3] * q; ua = ua * (1 - q[..., 0]) + q[..., 0]
    inside = S & (depth(S) > 3); d = np.abs(comp(out) - comp(Ls)).max(-1)[inside]; print("change of the assembled picture inside the character: mean %.2f, pixels changed by more than 16: %.2f%%" % (d.mean(), 100 * (d > 16).mean()))
    return out


def board(names, A, B, path, S=300):
    ft = korean_font(18)
    idx = sorted(range(len(A)), key=lambda i: -(A[i][..., 3] > 0).sum())[:18]; idx.sort(); cols = 6; rows = -(-len(idx) // cols); im = Image.new("RGB", (cols * S, rows * (2 * S + 52)), (245, 245, 245)); d = ImageDraw.Draw(im)
    for k, i in enumerate(idx):
        y, x = np.where((A[i][..., 3] > 0) | (B[i][..., 3] > 0)); sl = np.s_[y.min():y.max() + 1, x.min():x.max() + 1]
        for j, L in enumerate((A[i], B[i])):
            c = comp([L[sl]]).astype(np.uint8); s = min((S - 6) / c.shape[1], (S - 6) / c.shape[0], 4); c = cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_NEAREST); X, Y = k % cols * S, k // cols * (2 * S + 52) + j * (S + 25)
            d.text((X + 4, Y + 1), f"{names[i]} {'정리 후' if j else '정리 전'}", font=ft, fill=0); im.paste(Image.fromarray(c[..., ::-1]), (X + 3, Y + 25))
    im.save(path)


def main():
    sys.stdout.reconfigure(encoding="utf-8"); ap = argparse.ArgumentParser(description=__doc__); ap.add_argument("psd"); ap.add_argument("--out", required=True); ap.add_argument("--bg", type=int, nargs=3, metavar=("R", "G", "B"), help="old background colour; guessed from the edge when left out"); ap.add_argument("--all-layers", action="store_true", help="also use layers that are switched off"); a = ap.parse_args()
    L, size = load(a.psd, a.all_layers)
    if not L: sys.exit("STOP: no visible layers. Use --all-layers if they are switched off.")
    A = np.max([l[1][..., 3] for l in L], axis=0); y, x = np.where(A > 0); y0, x0, y1, x1 = max(y.min() - 8, 0), max(x.min() - 8, 0), min(y.max() + 9, size[1]), min(x.max() + 9, size[0]); names = [l[0] for l in L]; src = [l[1][y0:y1, x0:x1] for l in L]; print("layers:", ", ".join(names))
    out = clean(src, np.array(a.bg[::-1], float) if a.bg else None); os.makedirs(a.out + "/PNG", exist_ok=True); stem = os.path.splitext(os.path.basename(a.psd))[0]; psd = PSDImage.new("RGB", size, color=(255, 255, 255))
    for nme, N in zip(names, out):
        y, x = np.where(N[..., 3] > 0)
        if not len(y): print("empty after cleaning:", nme); continue
        q = N[y.min():y.max() + 1, x.min():x.max() + 1]; add_layer(psd, Image.fromarray(cv2.cvtColor(q, cv2.COLOR_BGRA2RGBA)), nme, int(y.min() + y0), int(x.min() + x0)); wr(f"{a.out}/PNG/{nme}.png", q)
    f = f"{a.out}/{stem}_clean.psd"; psd.save(f); back = list(PSDImage.open(f)); print("PSD layers read back:", len(back), "| all with real transparency:", all(np.asarray(l.topil().convert("RGBA"))[..., 3].min() == 0 and not l.has_mask() for l in back)); board(names, src, out, f"{a.out}/{stem}_before_after.png"); print("done:", os.path.abspath(a.out))

if __name__ == "__main__": main()

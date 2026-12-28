"""Outline clean-up of part PNGs. Gemini (agy login, image generation) redraws the parts on sheets; this script lines them up,
keeps the original pixels inside, takes only the edge, checks, and keeps the original where a check fails.
No API keys, no paid credits. Eyes, brows and mouth are never redrawn."""
import argparse, glob, json, os, re, shutil, subprocess, sys, tempfile, time
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); TOOLS = os.path.join(os.path.dirname(HERE), "tools"); sys.path.insert(0, HERE)
import marks

PLAIN = re.compile(r"(^|_)(eyes?|eyelid|eyeball|brows?|eyebrow|mouth|lips?|teeth|tongue|iris|pupil|lash|lashes|face_shadow)(_|\d|$)|눈|입|얼굴_?그림자", re.I)
W, H, GAP = 1536, 1024, 44
FREE = (int(W * .84), int(H * .78))      # lower right corner stays empty: Gemini prints its mark there
KEYS = {"green": (0, 255, 0), "magenta": (255, 0, 255), "blue": (0, 0, 255)}


class Stop(Exception): pass


def load(p): return np.array(Image.open(p).convert("RGBA"))
def pre(x): return np.dstack([x[..., :3] * (x[..., 3:] / 255.), x[..., 3]]).astype(np.float32)
def ell(r): return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)
def grow(m, r): return cv2.dilate(m.astype(np.uint8), ell(r)) > 0
def depth(m): return cv2.distanceTransform(np.pad(m.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]


def auditor():
    sys.path.insert(0, TOOLS); import audit_sprites; return audit_sprites.analyze_sprite


def quota(least=10):
    try: t = subprocess.run(["agy", "usage"], capture_output=True, text=True, encoding="utf-8", errors="ignore", stdin=subprocess.DEVNULL, timeout=40); t = t.stdout + t.stderr
    except (OSError, subprocess.TimeoutExpired) as e: raise Stop(f"agy usage did not answer ({type(e).__name__})")
    left = [int(x) for x in re.findall(r"Gemini Models\t.*?Remaining\t(\d+)%", t)]
    if not left: raise Stop("agy shows no Gemini quota: the login may have expired. Run `agy login` and try again.")
    print("Gemini left % (week, 5 hours):", left, flush=True)
    if min(left) <= least: raise Stop(f"only {min(left)}% of the Gemini limit is left")


def place(sizes, s):
    """Rows of parts at scale s, or None when they do not fit. The corner with the mark stays free."""
    x = y = GAP; row = 0; out = []
    for w, h in sizes:
        w, h = int(round(w * s)), int(round(h * s))
        if x + w > W - GAP: x, y, row = GAP, y + row + GAP, 0
        if x + w > W - GAP or y + h > H - GAP or (x + w > FREE[0] - GAP // 2 and y + h > FREE[1] - GAP // 2): return None
        out.append((x, y, w, h)); x += w + GAP; row = max(row, h)
    return out


def scale(sizes):
    for s in np.arange(5, .3, -.05):
        p = place(sizes, s)
        if p: return float(s), p
    raise Stop("a part is too large for the sheet")


def sheets(I, names, most=8, least=1.4):
    todo = sorted(names, key=lambda n: -I[n].shape[0]); out = []
    while todo:
        g = [todo.pop(0)]; size = lambda q: [I[n].shape[1::-1] for n in q]
        for n in list(todo):
            if len(g) < most and place(size(g + [n]), least): g.append(n); todo.remove(n)
        out.append((g, *scale(size(g))))
    return out


def key_colour(ims):
    px = np.vstack([i[i[..., 3] > 200][::7, :3] for i in ims]).astype(float); return max(KEYS, key=lambda k: np.percentile(np.sqrt(((px - KEYS[k]) ** 2).sum(1)), 1))


def make_sheet(I, g, s, pos, key):
    B = np.full((H, W, 3), KEYS[key], np.float32)
    for n, (x, y, w, h) in zip(g, pos):
        p = cv2.resize(pre(I[n]), (w, h), interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA); a = np.clip(p[..., 3:] / 255, 0, 1); B[y:y + h, x:x + w] = p[..., :3] + B[y:y + h, x:x + w] * (1 - a)
    return np.clip(B, 0, 255).astype(np.uint8)


def prompt(g, key):
    return f"""Edit the picture sheet.png. It shows {len(g)} separate cut-out parts of one cartoon character on a flat pure {key} background ({KEYS[key]}), in reading order: {', '.join(g)}. They were cut apart by a program, so their outer edges are damaged: ragged and stair-stepped lines, stretches without any outline, torn stubs, crumbs and leftovers of neighbouring parts.
Redraw every part with a finished, clean outline: one smooth, closed, even dark line all the way round, in the same dark colour and the same thickness as the good stretches of its own outline. Where the outline is missing, add it. Where the edge is torn, notched or cut, continue the shape as the smooth curve it obviously has and fill it with the neighbouring colour and shading. Remove stubs, crumbs and leftovers outside that curve, and close cracks.
Keep everything else exactly as it is: the same parts, the same shape, size, position, colours, shading, inner lines and patterns. Do not add, remove, merge, move, rotate or redesign anything. These are deliberately separate pieces: a hand may lack its thumb, a band or strap may simply end, a limb may stop at the joint. Never complete the anatomy or the garment, never add a finger, never extend a part beyond its present ends - just close the end with the outline where it stops now. Do not add new objects, text, shadows or glow. Glowing or golden rings keep their own thin line. The background stays the same flat pure {key} everywhere, also in the gaps. Keep the lower right corner empty.
"""


def generate(work, tag, sheet, pr, a):
    d = f"{work}/{tag}"; os.makedirs(d, exist_ok=True); got = glob.glob(d + "/out.*")
    if got: return got[0]
    if a.images >= a.max_images: raise Stop(f"the limit of {a.max_images} images is used up")
    quota(); a.images += 1; Image.fromarray(sheet).save(d + "/sheet.png"); t0 = time.time()
    cmd = ["agy", "--settings", '{"useG1Credits":false}', "--sandbox", "-p", pr + "Use your generate_image tool exactly ONCE with sheet.png as the input image to edit, landscape 3:2. Do not run commands. Then reply with the full path of the generated file."]
    try: t = subprocess.run(cmd, cwd=d, capture_output=True, text=True, encoding="utf-8", errors="ignore", stdin=subprocess.DEVNULL, timeout=a.timeout); t = t.stdout + t.stderr
    except subprocess.TimeoutExpired: raise Stop(f"Gemini gave no picture in {a.timeout} s ({tag})")
    open(d + "/log.txt", "w", encoding="utf-8").write(t); f = re.findall(r"brain[\\/][0-9a-f-]+[\\/][\w.-]+\.(?:jpg|jpeg|png|webp)", t); p = os.path.join(os.path.expanduser("~/.gemini/antigravity-cli"), f[-1]) if f else ""
    print(f"image {a.images} ({tag}): {time.time() - t0:.0f} s", flush=True)
    if not os.path.exists(p) or not f:
        why = "login expired, run `agy login`" if re.search(r"sign in|log ?in|unauthenticated|401", t, re.I) else "limit reached" if re.search(r"quota|rate limit|429|exhausted", t, re.I) else "no picture"; raise Stop(f"{why}, see {d}/log.txt")
    q = d + "/out" + os.path.splitext(p)[1]; shutil.copy(p, q); return q


def cut_out(rgb, key):
    """Colour and alpha of a drawing on the flat key colour."""
    k = np.float32(KEYS[key]); f = rgb.astype(np.float32); bg = np.median(f[:6].reshape(-1, 3), 0) if np.abs(np.median(f[:6].reshape(-1, 3), 0) - k).max() < 90 else k
    d = np.sqrt(((f - bg) ** 2).sum(2)); al = np.clip((d - 40) / 150, 0, 1); hi = grow(al < .98, 1); solid = ~hi
    if solid.any():      # edge pixels take the colour of the nearest solid one, so no key colour is left in the line
        _, lab = cv2.distanceTransformWithLabels((~solid).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL); t = np.zeros((lab.max() + 1, 3), np.float32); t[lab[solid]] = f[solid]; f = np.where(hi[..., None], t[lab], f)
        c = t[lab]; al = np.where(hi, np.clip(((rgb - bg) * (c - bg)).sum(2) / np.maximum(((c - bg) ** 2).sum(2), 1), 0, 1), al)
    return f, al


def take(o, gen, box, s, key):
    """Line the redrawn part up with the original and put the two together at the original size."""
    h, w = o.shape[:2]; x, y, bw, bh = box; q = GAP // 2 - 2; c = gen[max(0, y - q):y + bh + q, max(0, x - q):x + bw + q]; ox, oy = min(q, x), min(q, y); bg = np.float32(KEYS[key]); a = o[..., 3:] / 255.
    ref = cv2.resize((o[..., :3] * a + bg * (1 - a)).astype(np.float32), (bw, bh), interpolation=cv2.INTER_CUBIC); ref = cv2.copyMakeBorder(ref, oy, c.shape[0] - bh - oy, ox, c.shape[1] - bw - ox, cv2.BORDER_CONSTANT, value=[float(v) for v in bg])
    gray = lambda i: cv2.GaussianBlur(cv2.cvtColor(np.clip(i, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY), (5, 5), 0).astype(np.float32); core = cv2.resize((depth(o[..., 3] > 200) > 3).astype(np.uint8), (bw, bh), interpolation=cv2.INTER_NEAREST); core = cv2.copyMakeBorder(core, oy, c.shape[0] - bh - oy, ox, c.shape[1] - bw - ox, cv2.BORDER_CONSTANT)
    err = lambda i: float(np.abs(i.astype(np.float32) - ref)[core > 0].mean()) if core.any() else 0.; M = np.float32([[1, 0, 0], [0, 1, 0]]); r, e0 = c, err(c); e = e0
    for blur in (15, 5):
        try:
            _, M2 = cv2.findTransformECC(gray(ref), gray(c), M.copy(), cv2.MOTION_AFFINE, (3, 200, 1e-6), core, blur); r2 = cv2.warpAffine(c, M2, c.shape[1::-1], flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=[float(v) for v in bg])
            if err(r2) < e: M, r, e = M2, r2, err(r2)
        except cv2.error: pass
    f, al = cut_out(r, key); al = np.clip((al - .5) * 2.4 + .5, 0, 1)      # the generated picture is soft: without this a dark haze stays round the line
    f, al = f[oy:oy + bh, ox:ox + bw], al[oy:oy + bh, ox:ox + bw]; p = cv2.resize(np.dstack([f * al[..., None], al]).astype(np.float32), (w, h), interpolation=cv2.INTER_AREA); al = np.clip(p[..., 3], 0, 1); f = p[..., :3] / np.maximum(al, 1e-3)[..., None]
    m0 = o[..., 3] > 128; n, lab, st, _ = cv2.connectedComponentsWithStats((al > .06).astype(np.uint8), connectivity=8); drop = [i for i in range(1, n) if (m0[lab == i].mean() < .3)]; al[np.isin(lab, drop)] = 0      # loose bits the original never had
    good = o[..., 3] > 200; d = np.minimum(depth(good), depth(al > .8)); k = np.clip((d - 5) / 3, 0, 1); near = (d > 5) & (d < 14)      # 0 = redrawn edge, 1 = original inside
    if near.sum() > 30:      # same tone on both sides of the join
        g = near.astype(np.float32); sm = lambda v: cv2.GaussianBlur(v, (0, 0), 9); f = f + np.clip(sm((o[..., :3] - f) * g[..., None]) / np.maximum(sm(g), 1e-3)[..., None], -14, 14) * (k[..., None] * .5 + .5)
    rgb = f * (1 - k[..., None]) + o[..., :3] * k[..., None]; A = al * (1 - k) + o[..., 3] / 255. * k; out = np.dstack([np.clip(np.round(rgb), 0, 255), np.clip(np.round(A * 255), 0, 255)]).astype(np.uint8); out[out[..., 3] < 6] = 0
    return out, dict(fit=[round(e0, 1), round(e, 1)], dropped=len(drop))


def edge(im):
    """Roughness and evenness of the outline: share of the edge without a dark line, spread of the line width, wobble in px."""
    a = im[..., 3]; m = cv2.copyMakeBorder((a > 128).astype(np.uint8), 8, 8, 8, 8, cv2.BORDER_CONSTANT); rgb = cv2.copyMakeBorder(im[..., :3], 8, 8, 8, 8, cv2.BORDER_CONSTANT).astype(np.float32); dark = (rgb @ np.float32([.299, .587, .114]) < 115) & (m > 0); cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); wob, wid, bare, tot = [], [], 0, 0; inner = cv2.distanceTransform(dark.astype(np.uint8), cv2.DIST_L2, 5); peak = cv2.dilate(inner, ell(3)); near = grow(dark, 3)
    for c in cs:
        if cv2.contourArea(c) < 30: continue
        p = c.reshape(-1, 2); q = p.astype(float); n = len(q); r = 5; k = np.exp(-.5 * (np.arange(-r, r + 1) / 2.2) ** 2); k /= k.sum(); z = np.stack([np.convolve(np.pad(q[:, i], (r, r), mode="wrap"), k, "valid") for i in (0, 1)], 1) if n > r else q
        wob += list(np.hypot(*(q - z).T)); on = near[p[:, 1], p[:, 0]]; bare += int((~on).sum()); tot += n; wid += list(2 * peak[p[on][:, 1], p[on][:, 0]])
    wid = np.array([x for x in wid if x < 14]); return dict(bare=round(100 * bare / max(1, tot), 1), width=round(float(np.median(wid)), 1) if len(wid) else 0, uneven=round(float(np.std(wid)), 2) if len(wid) else 0, wobble=round(float(np.mean(wob)), 3) if wob else 0)


def judge(o, r, fit):
    m, n = o[..., 3] > 128, r[..., 3] > 128; core = np.minimum(depth(m), depth(n)) > 10; d = np.abs(o.astype(int) - r).max(2) > 16; e0, e1 = edge(o), edge(r); bad = []
    x = dict(inside=round(100 * float(d[core].mean()), 2) if core.any() else 0., area=round(100 * (float(n.sum()) / max(1, float(m.sum())) - 1), 1), overlap=round(float((m & n).sum() / max(1, (m | n).sum())), 3), before=e0, after=e1, **fit)
    c, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); hull = np.zeros(m.shape, np.uint8); cv2.fillPoly(hull, [cv2.convexHull(np.vstack(c))], 1); new = n & ~grow(m, 3); x["invented"] = round(100 * float((new & ~grow(hull, 1)).sum()) / max(1, m.sum()), 1)
    far = n & (cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5) > .11 * np.sqrt(m.sum())); x["added_far"] = round(100 * float(far.sum()) / max(1, m.sum()), 1)
    semi = lambda q: round(float(((q[..., 3] > 12) & (q[..., 3] < 200)).sum() / max(1, cv2.Canny(((q[..., 3] > 128) * 255).astype(np.uint8), 50, 100).astype(bool).sum())), 2); x["haze"] = [semi(o), semi(r)]
    if x["inside"] > 1: bad.append(f"inside changed {x['inside']}%")
    if abs(x["area"]) > (22 if m.sum() < 1500 else 15) or x["overlap"] < (.75 if m.sum() < 1500 else .85): bad.append(f"shape changed (area {x['area']:+}%, overlap {x['overlap']})")
    if x["invented"] > 3.5 or x["added_far"] > 1.5: bad.append(f"something was added to the shape ({x['invented']}% / {x['added_far']}%)")      # approved parts: at most 2.3 / 0
    if x["haze"][1] > 1.4: bad.append("hazy edge")
    if fit["fit"][1] > 22: bad.append(f"redrawn part does not line up ({fit['fit'][1]})")
    if e1["bare"] > e0["bare"] + 3 or e1["wobble"] > max(e0["wobble"] * 1.1, .3): bad.append("edge is not cleaner")
    if marks.find(r)[0] in ("floating", "on art") and marks.find(o)[0] == "none": bad.append("Gemini mark in the part")
    return bad, x


def font(s):
    try: return ImageFont.truetype("arial.ttf", s)
    except OSError: return ImageFont.load_default()


def comparison(names, cols, path, S=230, Z=60):
    """One row per part: every column whole, then the spot that changed most, enlarged."""
    f = font(14); B = Image.new("RGB", ((S + 6) * 2 * len(cols), (S + 22) * len(names) + 24), "white"); d = ImageDraw.Draw(B); on = lambda x: (x[..., :3] * (x[..., 3:] / 255.) + np.array([120, 190, 150]) * (1 - x[..., 3:] / 255.)).astype(np.uint8)
    for k, (t, _) in enumerate(cols * 2): d.text((k * (S + 6) + 4, 4), t + (" - edge" if k >= len(cols) else ""), fill="black", font=f)
    for j, n in enumerate(names):
        I = [g(n) for _, g in cols]; e = cv2.blur(np.abs(pre(I[0]) - pre(I[1])).mean(2) + 1e-3 * np.abs(pre(I[0]) - pre(I[-1])).mean(2), (Z // 2,) * 2); h, w = e.shape; y, x = np.unravel_index(e.argmax(), e.shape); y, x = int(np.clip(y - Z // 2, 0, max(0, h - Z))), int(np.clip(x - Z // 2, 0, max(0, w - Z))); Y = 24 + j * (S + 22); d.text((4, Y), n, fill="black", font=f)
        for k, im in enumerate(I):
            for off, q, m in ((0, on(im), Image.LANCZOS), (len(cols), on(im)[y:y + Z, x:x + Z], Image.NEAREST)): q = Image.fromarray(q); s = S / max(q.size); B.paste(q.resize((max(1, int(q.width * s)), max(1, int(q.height * s))), m), ((off + k) * (S + 6), Y + 18))
    B.save(path)


def into_psd(src, png, out):
    """New PSD: same layers and places, cleaned pictures. Layers without a PNG of the same name and size are copied."""
    from psd_tools import PSDImage
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "split-parts", "scripts")); import split_parts as sp
    P = PSDImage.open(src); N = PSDImage.new("RGB", P.size, color=(255, 255, 255)); same, left, was, off = [], [], [], []
    for l in P.descendants():
        if l.is_group() or not l.width or not l.height: continue
        im = l.topil().convert("RGBA"); f = f"{png}/{l.name}.png"; q = Image.open(f).convert("RGBA") if os.path.exists(f) else None; e = (q.width - im.width, q.height - im.height) if q else (1, 1); k = e[0] // 2; ok = e[0] == e[1] == 2 * k and 0 <= k <= 8      # PNGs may carry the same empty border on every side
        if ok: im = q
        else: k = 0
        (same if ok else left).append(l.name); was.append((l.name, l.top - k, l.left - k, *im.size)); off += [k] if ok else []; sp.add_layer(N, im, l.name, l.top - k, l.left - k)
    if not same: print("STOP: no layer fits a PNG by name and size, no PSD written"); return
    N.save(out); now = [(l.name, l.top, l.left, *l.size) for l in PSDImage.open(out).descendants() if not l.is_group()]
    print("PSD:", out, "| layers replaced:", len(same), "| copied as they were:", len(left), left, "| names, order and places as in the source:", now == was, f"({len(now)} layers, empty border {sorted(set(off))} px)")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("png", help="folder with the part PNGs"); ap.add_argument("--out", required=True, help="new folder for the result"); ap.add_argument("--psd", help="PSD with the same layer names: also writes a PSD with the cleaned parts"); ap.add_argument("--only", nargs="*"); ap.add_argument("--work", help="use the same work folder again to reuse finished images")
    ap.add_argument("--retries", type=int, default=1, help="extra images for parts that failed a check"); ap.add_argument("--max-images", type=int, default=4); ap.add_argument("--timeout", type=int, default=400); ap.add_argument("--dry", action="store_true", help="only make the sheets and count the images"); ap.add_argument("--ref", help="test only: folder with approved versions to compare with, never shown to Gemini"); a = ap.parse_args(); a.images = 0
    src = sorted(f for f in glob.glob(a.png + "/*.png") if not a.only or os.path.basename(f)[:-4] in a.only)
    if not src: sys.exit("STOP: no PNGs in " + a.png)
    if os.path.exists(a.out) and os.listdir(a.out): sys.exit("STOP: the result folder is not empty: " + a.out)
    work = a.work or tempfile.mkdtemp(prefix="gemini_outline_"); os.makedirs(work + "/in", exist_ok=True); print("work folder:", work)
    for f in src: shutil.copy2(f, work + "/in")
    names = [os.path.basename(f)[:-4] for f in src]; I = {n: load(f"{work}/in/{n}.png") for n in names}; audit = auditor(); best, why, stopped = {}, {n: ["never redrawn (eyes, brows, mouth)"] if PLAIN.search(n) else ["not reached"] for n in names}, None; todo = [n for n in names if not PLAIN.search(n)]
    try:
        for t in range(a.retries + 1):
            S = sheets(I, todo) if todo else []
            if S: print(f"round {t + 1}: {len(todo)} parts on {len(S)} sheets, scales {[round(s, 2) for _, s, _ in S]}", flush=True)
            for j, (g, s, pos) in enumerate(S):
                key = key_colour([I[n] for n in g]); B = make_sheet(I, g, s, pos, key)
                if a.dry: Image.fromarray(B).save(f"{work}/sheet_{t}_{j}.png"); continue
                G = np.array(Image.open(generate(work, f"r{t}_{j}_" + "-".join(g)[:60], B, prompt(g, key), a)).convert("RGB")); G = cv2.resize(G, (W, H), interpolation=cv2.INTER_AREA if G.shape[1] > W else cv2.INTER_CUBIC)
                for n, box in zip(g, pos):
                    r, fit = take(I[n], G, box, s, key); bad, num = judge(I[n], r, fit); why[n] = bad
                    if not bad: best[n] = (r, num)
                    else: print("  not accepted:", n, bad, flush=True); Image.fromarray(r).save(f"{work}/{n}_rejected{t}.png")
            if a.dry: print("dry run, nothing generated"); return
            todo = [n for n in todo if n not in best]
    except Stop as e: stopped = str(e); print("STOP:", stopped)
    os.makedirs(a.out + "/PNG", exist_ok=True); rep = dict(stopped=stopped, images=a.images, work=work, parts={})
    for n in names:
        Image.fromarray(best[n][0]).save(f"{a.out}/PNG/{n}.png") if n in best else shutil.copy2(f"{work}/in/{n}.png", a.out + "/PNG"); rep["parts"][n] = dict(cleaned=n in best, original_kept_because=[] if n in best else why[n], **(best[n][1] if n in best else {}))
    same = sorted(os.listdir(a.out + "/PNG")) == sorted(n + ".png" for n in names) and all(Image.open(f"{a.out}/PNG/{n}.png").size == I[n].shape[1::-1] for n in names); rep["files_and_sizes_match"] = same; R = {n: load(f"{a.out}/PNG/{n}.png") for n in names}; cols = [("original", I.get), ("result", R.get)]
    for n in names: rep["parts"][n]["audit_score"] = [audit(f"{work}/in/{n}.png")["score"], audit(f"{a.out}/PNG/{n}.png")["score"]]
    if a.ref:
        T = {n: load(f"{a.ref}/{n}.png") for n in names}; cols.append(("approved", T.get))
        for n in names:
            o, r, g = pre(I[n]), pre(R[n]), pre(T[n]); u = ~marks.mask(T[n]); q = lambda x, y: float(np.abs(x - y).mean(2)[u].sum()); rep["parts"][n]["vs_approved"] = dict(difference_left=round(q(r, g) / max(1, q(o, g)), 2), edge=edge(np.where(u[..., None], T[n], 0).astype(np.uint8)))
    comparison(names, cols, a.out + "/comparison.png"); json.dump(rep, open(a.out + "/report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for n, p in rep["parts"].items(): print(f"{n:14s}", "cleaned" if p["cleaned"] else "ORIGINAL KEPT: " + ", ".join(p["original_kept_because"]), json.dumps({k: v for k, v in p.items() if k not in ("cleaned", "original_kept_because")}))
    print("files and sizes match:", same, "| cleaned:", len(best), "of", len(names), "| images made:", a.images)
    if a.psd and not stopped: into_psd(a.psd, a.out + "/PNG", f"{a.out}/{os.path.splitext(os.path.basename(a.psd))[0]}_outline.psd")
    print("result:", os.path.abspath(a.out)); sys.exit(2 if stopped else 0)


if __name__ == "__main__": main()

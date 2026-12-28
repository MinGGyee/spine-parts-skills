"""Split the big parts of a layered PSD again, at the joints, for Spine cut-out animation.
Rule taken from an animator's own Spine work: the limb behind goes on under the part in front as a ROUND end centred on the
pivot, so it looks the same at every angle. Cutting: Codex (ChatGPT login). Hidden areas: Codex / agy logins. No API keys."""
import argparse, glob, json, os, re, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
from psd_tools import PSDImage
HERE = os.path.dirname(os.path.abspath(__file__))
for s in ("split-parts", "clean-seams"): sys.path.insert(0, os.path.join(HERE, "../..", s, "scripts"))
import split_parts as sp, clean_seams as cs
BG = (150, 175, 150); S = 3; PAD = 14
SPEC = {
"leg": """- thigh: trouser leg with its straps and pouch, down to the top edge of the boot or cuff
- calf: boot shaft or shin WITH its turned-over cuff, down to the ankle
- foot: shoe from the ankle down (toe cap, instep, heel, sole)
Order: thigh behind calf, calf behind foot. Joints: knee (thigh/calf), ankle (calf/foot). root = the hip pivot inside the thigh top.""",
"arm": """- shoulder: shoulder armour or shoulder flap (all its plates), if there is one
- upperarm: sleeve from the shoulder to the top edge of the bracer or cuff
- forearm: bracer or lower arm, down to the wrist
- hand: glove or hand with its back plate and all fingers
- weapon: the held thing, if there is one (whole: blade, guard, grip, pommel)
Order from back to front: weapon, upperarm, forearm, hand, shoulder (change it only where the drawing clearly shows otherwise). Joints: shoulder (upperarm/shoulder, pivot in the centre of the rounded top of the upper arm), elbow (upperarm/forearm), wrist (forearm/hand), grip (weapon/hand). root = the shoulder pivot inside the upper arm top.""",
"torso": """- cape: cape or cloak behind the body, if there is one
- pelvis: everything seen between and behind the skirt flaps (shirt tails, shorts). "full" = the complete rounded hip mass up to under the belt, filled with the trouser or shirt cloth
- skirt_R, skirt_L: the coat or skirt flaps under the belt, one per side
- chest: neck and upper body down to under the belt. "full" = one closed torso shape, the neck standing free as a rounded column, the chest complete under the scarf
- belt: the waist belts, without the pouches
- pouch_R, pouch_L: hanging pouches
- scarf: scarf or collar round the neck
Order from back to front: cape, pelvis, skirt_R, skirt_L, chest, belt, pouches, scarf. Joints: waist (pelvis/belt), and for each pouch (belt/pouch), skirt flap (pelvis/skirt), scarf (chest/scarf), cape (cape/chest). root = the centre of the hips.""",
"head": """- head: face, all hair, ears, headband on the head
- hair_top: the single lock standing up on top of the head, if there is one
- band_tail: the hanging tails and knot of the headband, if there are any
Order from back to front: band_tail, hair_top, head. Joints: (hair_top/head) and (band_tail/head), pivot just inside the head where the piece starts. root = the neck pivot, just above the chin line."""}
RANGE = {"knee": (-70, 70), "elbow": (-70, 70), "ankle": (-35, 35), "wrist": (-40, 40), "hip": (-40, 40), "shoulder": (-60, 60), "neck": (-15, 15)}
disk = lambda c, r, sh: cv2.circle(np.zeros(sh, np.uint8), (int(round(c[0])), int(round(c[1]))), max(int(round(r)), 0), 1, -1) > 0
el = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)
dt = lambda m: cv2.distanceTransform(np.pad(m.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]


def mosaic(L, only):
    """Lay the layers side by side, enlarged. cover = where a layer in front would hide new paint."""
    cell = []; x = 0; H = 0
    for i, (n, a) in enumerate(L):
        if only and n not in only: continue
        y, xx = np.where(a[..., 3] > 0); b = (max(xx.min() - PAD, 0), max(y.min() - PAD, 0), min(xx.max() + PAD + 1, a.shape[1]), min(y.max() + PAD + 1, a.shape[0]))
        cov = np.zeros(a.shape[:2], bool)
        for _, f in L[i + 1:]: cov |= f[..., 3] > 250
        cell.append(dict(name=n, i=i, box=b, x=x, im=a[b[1]:b[3], b[0]:b[2]], cover=cov[b[1]:b[3], b[0]:b[2]])); x += b[2] - b[0]; H = max(H, b[3] - b[1])
    M = np.zeros((H, x, 4), np.uint8); C = np.zeros((H, x), bool)
    for c in cell: h, w = c["im"].shape[:2]; M[:h, c["x"]:c["x"] + w] = c["im"]; C[:h, c["x"]:c["x"] + w] = c["cover"]
    return cell, M, C


def flat(im, bg=BG): a = im[..., 3:] / 255.; return (im[..., :3] * a + np.array(bg, float) * (1 - a)).astype(np.uint8)


def ask(c, work, whole, spec):
    d = f"{work}/cut_{c['name']}"; os.makedirs(d, exist_ok=True); v = cv2.resize(flat(c["im"]), None, fx=S, fy=S, interpolation=cv2.INTER_CUBIC); sp.wr(d + "/image.png", v); sp.wr(d + "/character.png", whole); H, W = v.shape[:2]
    return sp.ask_json(d, sp.RULE + f"""image.png ({W}x{H}) shows one part ("{c['name']}") of a cartoon character on a flat green-grey background; character.png shows the whole character for reference. Cut this part again into smaller parts for cut-out bone animation in Spine. _R/_L means the character's own right/left. Use these names and leave out a part that does not exist:
{spec}
Cut along edges that are DRAWN (cuff edge, bracer edge, strap, seam), never through the middle of plain cloth when a drawn edge is near. The dark outline between two parts belongs to the part in front.
For every part give:
- "visible": polygon(s) of its visible pixels, 20-90 points, following the drawn outline closely. Together they cover the whole drawing with no gaps.
- "full": ONE polygon of the complete natural shape if nothing covered it: limbs go on under the part in front past the joint and end in a smooth round end; a held thing goes on through the hand.
- "fill": one sentence: what belongs in the hidden area (material, colour), and what must not be drawn there.
- "z": unique integer, larger is nearer the viewer.
For every joint give "name", "back" (part behind), "front" (part in front), "child" (the one further from the body), and "pivot" [x,y]: on the centre line of the limb, INSIDE the front part, about half a limb width past its edge, so that a circle round the pivot as wide as the limb stays inside the drawing.
Zoom in on each cut. Overlay the polygons and pivots once and correct any that miss.
Write result.json: {{"parts":[{{"name":"...","z":1,"fill":"...","visible":[[[x,y],...]],"full":[[x,y],...]}}],"joints":[{{"name":"...","back":"...","front":"...","child":"...","pivot":[x,y]}}],"root":[x,y]}}
Coordinates are pixels of image.png. Finish by replying DONE.""", "medium", 560)


def poly(ps, h, w):
    f = np.zeros((h * S, w * S), np.uint8)
    for q in ps: cv2.fillPoly(f, [np.array(q, np.int32)], 1)
    return f[S // 2::S, S // 2::S] > 0


def cut(cell, M, C, work, whole, specs, edits):
    kind = lambda n: next((k for k in SPEC if n.lower().startswith(k)), None)
    for c in cell:
        if not (specs.get(c["name"]) or kind(c["name"])): sp.die(f"no part list for layer {c['name']}; give one with --spec")
    with ThreadPoolExecutor(6) as ex: R = list(ex.map(lambda c: ask(c, work, whole, specs.get(c["name"]) or SPEC[kind(c["name"])]), cell))
    h, w = M.shape[:2]; ps, joints = [], []; lab = np.zeros((h, w), np.int32)
    for c, r in zip(cell, R):
        q = sorted(r["parts"], key=lambda p: p["z"]); base = len(ps); ch, cw = c["im"].shape[:2]; l = np.zeros((ch * S, cw * S), np.int32)
        for k, p in enumerate(q, 1):
            for g in p["visible"]:
                if len(g) > 2: cv2.fillPoly(l, [np.array(g, np.int32)], k)
        fg3 = cv2.resize((c["im"][..., 3] > 0).astype(np.uint8), None, fx=S, fy=S, interpolation=cv2.INTER_NEAREST) > 0; miss = 100 * (fg3 & (l == 0)).sum() / fg3.sum(); l[~fg3] = 0; l = sp.tidy(sp.nearest(l, fg3), fg3, len(q))
        l = l[S // 2::S, S // 2::S].copy(); fg = c["im"][..., 3] > 0; l[~fg] = 0; l = sp.nearest(l, fg)
        res = cs.recut(c["im"][..., :3].copy(), l, len(q), 3); l = np.where(fg, res[0] if isinstance(res, tuple) else res, 0)
        cv = C[:ch, c["x"]:c["x"] + cw]; lone = fg & ~(cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, el(1)) > 0); gone = poly(edits.get("drop", {}).get(c["name"], []), ch, cw) & (cv2.dilate(cv.astype(np.uint8), el(1)) > 0)
        l[gone | lone] = 0; M[:ch, c["x"]:c["x"] + cw][gone | lone] = 0
        lum = c["im"][..., :3].mean(2)
        for k in range(1, len(q) + 1):  # loose crumbs, and cloth seen through a narrow gap of a front part, go to the part they touch, or away
            n, t, st, _ = cv2.connectedComponentsWithStats((l == k).astype(np.uint8))
            for u in range(1, n):
                if st[u, 4] < min(300, .12 * st[1:, 4].max()):
                    w_ = t == u; o = l[(cv2.dilate(w_.astype(np.uint8), np.ones((3, 3))) > 0) & ~w_]; o = o[(o > 0) & (o != k)]; l[w_] = np.bincount(o).argmax() if len(o) else 0
                    if not len(o): M[:ch, c["x"]:c["x"] + cw][w_] = 0
        if gone.any() or lone.any(): print(c["name"], "old wrong paint removed:", int(gone.sum()), "px | hair-thin bits removed:", int(lone.sum()), "px")
        lab[:ch, c["x"]:c["x"] + cw] = np.where(l > 0, l + base, 0)
        for k, p in enumerate(q, 1):
            f = np.zeros((ch * S, cw * S), np.uint8); cv2.fillPoly(f, [np.array(p["full"], np.int32)], 1); F = np.zeros((h, w), bool); f = (f[S // 2::S, S // 2::S] > 0) & ~gone; nmx = c["name"] + "_" + p["name"]; ex_ = poly(edits.get("extend", {}).get(nmx, []), ch, cw); f |= ex_; K = np.zeros((h, w), bool); K[:ch, c["x"]:c["x"] + cw] = ex_ & (nmx in edits.get("keep", [])); F[:ch, c["x"]:c["x"] + cw] = f
            ps.append(dict(name=c["name"] + "_" + re.sub(r"\W", "_", p["name"]) if p["name"] != c["name"] else p["name"], short=p["name"], cell=c, fill=p.get("fill", ""), line=True, keep=K, full=F, first=base + 1, last=base + len(q)))
        nm = {p["short"]: base + k for k, p in enumerate(ps[base:])}; at = lambda v: (v[0] / S + c["x"], v[1] / S)
        for j in r.get("joints", []):
            if j["back"] in nm and j["front"] in nm: joints.append(dict(name=j["name"], back=nm[j["back"]], front=nm[j["front"]], child=nm.get(j.get("child"), nm[j["front"]]), p=at(r["root"] if "shoulder" in j["name"].lower() else j["pivot"]), cell=c))
        c["root"] = at(r["root"]); print(c["name"], "->", ", ".join(p["short"] for p in ps[base:]), "| left uncovered by GPT: %.1f%%" % miss)
    return ps, joints, lab


def round_ends(ps, joints, lab, C):
    """Give the part behind a round end centred on the pivot; the pivot moves to where the biggest circle fits."""
    fg = lab > 0; yy, xx = np.mgrid[:lab.shape[0], :lab.shape[1]]
    for j in joints:
        B, F = lab == j["back"] + 1, lab == j["front"] + 1; limb = any(k in j["name"].lower() for k in ("knee", "elbow", "ankle", "wrist"))
        U = B | F; D = dt(U); d = np.hypot(xx - j["p"][0], yy - j["p"][1]); W = 2 * D[(d < 25) & U].max() if ((d < 25) & U).any() else 10
        near = (d < .45 * W) & F & (dt(~B) > .15 * W) if limb else (d < 1)
        t = B & (cv2.dilate(F.astype(np.uint8), el(2)) > 0); side = np.zeros(d.shape)
        if limb and t.sum() > 3:  # stay on the centre line of the limb behind
            q = np.array([xx[t].mean(), yy[t].mean()]); k = B & (np.hypot(xx - q[0], yy - q[1]) < 1.2 * W); v = q - np.array([xx[k].mean(), yy[k].mean()]); v /= max(np.hypot(*v), 1e-3); side = np.abs((xx - q[0]) * v[1] - (yy - q[1]) * v[0]); near = (np.hypot(xx - q[0], yy - q[1]) < .6 * W) & F & (dt(~B) > .15 * W)
        if limb and near.any(): y, x = np.unravel_index((np.where(near, D - 1.2 * side, -1e9)).argmax(), D.shape); j["p"] = (float(x), float(y))
        x, y = int(round(j["p"][0])), int(round(j["p"][1])); j["r"] = float(max(min(D[y, x] - 1, .62 * W), 3)) if limb else 0.; j["limb"] = limb; j["run"] = B.copy()
        if limb:  # the straight run from the visible limb into the circle
            m = (disk(j["p"], j["r"], lab.shape) | (B & (d < 3 * j["r"]))).astype(np.uint8); cn, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); hull = np.zeros_like(m); cv2.fillPoly(hull, [cv2.convexHull(np.vstack(cn))], 1)
            j["run"] = hull > 0; p = ps[j["back"]]; beyond = p["full"] & F & (d > j["r"]) & (dt(~B) > 2); p["full"] = (p["full"] & ~beyond) | ((hull > 0) & U)
    near_c = cv2.dilate(C.astype(np.uint8), el(1)) > 0
    for k, p in enumerate(ps):
        front = (lab > k + 1) & (lab <= p["last"]); inside = np.zeros_like(fg); c = p["cell"]; inside[:c["im"].shape[0], c["x"]:c["x"] + c["im"].shape[1]] = True
        p["must"] = p["keep"].copy()
        for j in joints:
            if j["limb"] and j["back"] == k: p["must"] |= j["run"]
        p["m"] = lab == k + 1; h = p["full"] & (front | (~fg & near_c & inside)); q = (h | p["m"]).astype(np.uint8); n, l = cv2.connectedComponents(q); keep = np.unique(l[p["m"]]); p["h"] = h & np.isin(l, keep[keep > 0])
        ho = (cv2.morphologyEx(p["m"].astype(np.uint8) | p["h"].astype(np.uint8), cv2.MORPH_CLOSE, el(3)) > 0) & front; p["h"] |= ho


def up(m): return cv2.resize(m.astype(np.uint8), None, fx=S, fy=S, interpolation=cv2.INTER_NEAREST) > 0


def paint(ps, M, lab, fills, plain=()):
    """Final layers in mosaic space. Visible pixels are the original ones; every hidden pixel is filled, closed by an outline."""
    out = []; I = M.astype(np.float32); fills = {k: v for k, v in fills.items() if k not in plain}
    for k, p in enumerate(ps):
        L = np.zeros(M.shape, np.float32); m = p["m"]; L[m] = I[m]
        if p["name"] in fills:  # keep the shape the painter closed; only round joint ends must be full
            ok = (cv2.morphologyEx(((fills[p["name"]][1] > .5) | m).astype(np.uint8), cv2.MORPH_CLOSE, el(2)) > 0) | p["must"] | (cv2.dilate(m.astype(np.uint8), el(2)) > 0); t = ok & (m | p["h"]); t = cv2.morphologyEx(t.astype(np.uint8), cv2.MORPH_OPEN, el(2)) > 0; n, l = cv2.connectedComponents((t | m).astype(np.uint8)); keep = np.unique(l[m]); p["h"] = p["h"] & t & np.isin(l, keep[keep > 0])
        h = p["h"]
        if h.any() and m.any():
            solid = m & (dt(m) > 3) & (M[..., 3] == 255); solid = solid if solid.sum() > 20 else m; lum = I[..., :3].mean(2); near = m & (cv2.dilate(h.astype(np.uint8), el(12)) > 0) & solid; ref = near if near.sum() > 20 else solid; t = np.percentile(lum[ref], 25); flatc = ref & (lum >= t)
            _, ix = cv2.distanceTransformWithLabels((~flatc).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL); lut = np.zeros((ix.max() + 1, 3), np.float32); lut[ix[flatc]] = I[flatc][:, :3]; E = cv2.GaussianBlur(lut[ix], (0, 0), 4)
            if p["name"] in plain: E[:] = np.median(I[solid & (lum >= np.percentile(lum[solid], 25))][:, :3], axis=0)
            if p["name"] in fills: f, a = fills[p["name"]]; E = E * (1 - a[..., None]) + f * a[..., None]
            whole = m | h; rim = h & (dt(whole) <= 2.2); edge = m & (dt(m) <= 2.5); ink = I[edge][:, :3]; il = ink.mean(1) if len(ink) else np.array([]); col = np.median(ink[il <= np.percentile(il, 30)], axis=0) if len(ink) > 10 else np.array([30, 45, 75.])
            if p["line"]: a = np.clip(2.6 - dt(whole), 0, 1)[..., None]; E = np.where(h[..., None], E * (1 - a) + col * a, E)
            L[h, :3] = E[h]; L[h, 3] = 255
        out.append(L)
    # soft cut edges: the front pixel gets see-through, and its colour is solved so that both layers still add up to the original
    under = np.zeros(M.shape, np.float32)
    for k, p in enumerate(ps):
        if k + 1 == p["first"]: under[:] = 0
        s = p["m"] & (dt(p["m"]) < 1.5) & (M[..., 3] == 255) & (under[..., 3] > 254)
        if s.any():
            E, T = under[s][:, :3], I[s][:, :3]; a = np.clip(cv2.GaussianBlur(p["m"].astype(np.float32), (3, 3), 0)[s] * 1.15, .5, 1); need = np.where(T < E, 1 - T / np.maximum(E, 1), (T - E) / np.maximum(255 - E, 1)).max(1); a = np.ceil(np.clip(np.maximum(a, need), .5, 1) * 255) / 255
            out[k][s, :3] = np.clip(np.round((T - (1 - a[:, None]) * E) / a[:, None]), 0, 255); out[k][s, 3] = a * 255
        q = out[k]; a = q[..., 3:] / 255; under[..., :3] = under[..., :3] * (1 - a) + q[..., :3] * a; under[..., 3:] = under[..., 3:] * (1 - a) + 255 * a
    return [np.clip(np.round(o), 0, 255).astype(np.uint8) for o in out]


def turn(L, p, a): 
    if abs(a) < .01: return L
    q = L.astype(np.float32); q[..., :3] *= q[..., 3:] / 255; q = cv2.warpAffine(q, cv2.getRotationMatrix2D(p, a, 1), (L.shape[1], L.shape[0]), flags=cv2.INTER_LINEAR); q[..., :3] /= np.maximum(q[..., 3:] / 255, 1e-3); return np.clip(q, 0, 255).astype(np.uint8)


def main():
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True); ap = argparse.ArgumentParser(description=__doc__); ap.add_argument("psd"); ap.add_argument("--out", required=True); ap.add_argument("--only", nargs="*"); ap.add_argument("--spec", nargs="*", default=[], metavar="LAYER=FILE")
    ap.add_argument("--edits", help="JSON: drop {layer:[polygon]} removes old wrong paint that a front layer hides, extend {layer_part:[polygon]} adds hidden shape; coordinates of cut_<layer>/image.png; keep [layer_part] keeps the extended shape in full even where the painter left it out; plain [layer_part] uses one flat colour instead of the painting"); ap.add_argument("--stage", choices=["cut", "all"], default="all"); ap.add_argument("--models", default="gpt,gemini"); ap.add_argument("--max-images", type=int, default=0); ap.add_argument("--pick", nargs="*", default=[]); ap.add_argument("--work"); ap.add_argument("--quota-stop", type=float, default=90); ap.add_argument("--allow-credits", action="store_true"); a = ap.parse_args()
    stem = os.path.splitext(os.path.basename(a.psd))[0]; work = os.path.abspath(a.work or os.path.join(tempfile.gettempdir(), "split_joints", stem)); os.makedirs(work, exist_ok=True); os.makedirs(a.out, exist_ok=True); print("work folder:", work)
    if not a.allow_credits: sp.quota(a.quota_stop)
    L, size = cs.load(a.psd, 0); whole = cs.comp([l for _, l in L]).astype(np.uint8); cell, M, C = mosaic(L, a.only); specs = {x.split("=", 1)[0]: open(x.split("=", 1)[1], encoding="utf-8").read() for x in a.spec}
    a.ed = json.load(open(a.edits, encoding="utf-8")) if a.edits else {}; ps, joints, lab = cut(cell, M, C, work, whole, specs, a.ed); round_ends(ps, joints, lab, C)
    big = cv2.resize(flat(M), None, fx=S, fy=S, interpolation=cv2.INTER_CUBIC); B = [dict(p, m=up(p["m"]), h=up(p["h"])) for p in ps]; sh = sp.sheets(B, big, work); models = a.models.split(",")
    rng = np.random.RandomState(4); col = rng.randint(40, 255, (len(ps) + 1, 3)); v = big * .5 + col[np.kron(lab, np.ones((S, S), int))] * .5; v[up(lab == 0)] = big[up(lab == 0)]; v = v.astype(np.uint8)
    for p in B: cn, _ = cv2.findContours(p["h"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(v, cn, -1, (255, 0, 255), 1)
    for j in joints: q = tuple(int(t * S) for t in j["p"]); cv2.circle(v, q, 6, (0, 0, 255), -1); cv2.circle(v, q, int(j["r"] * S), (255, 255, 255), 2)
    for c in cell: cv2.circle(v, tuple(int(t * S) for t in c["root"]), 7, (255, 0, 0), -1)
    sp.wr(f"{a.out}/{stem}_cut.png", v); made = lambda n, m: bool(glob.glob(f"{work}/fill{n}_{m}/out.*")); new = sum(not made(n, m) for n in range(len(sh)) for m in models); print("parts:", len(ps), "| hidden pixels:", {p["name"]: int(p["h"].sum()) for p in ps if p["h"].any()}); print("sheets:", len(sh), "| new images needed:", new)
    if a.stage == "cut": return
    sys.modules["split_joints"] = sys.modules["__main__"]; import finish; finish.run(a, stem, work, L, size, cell, M, C, ps, joints, lab, big, B, sh, models, new)


if __name__ == "__main__": main()

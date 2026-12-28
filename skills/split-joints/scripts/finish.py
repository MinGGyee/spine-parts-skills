"""Second half of split_joints: paint, rotate every joint to check it, write the PSD, PNGs, pivots and boards."""
import json, os
from concurrent.futures import ThreadPoolExecutor
import cv2, numpy as np
from PIL import Image, ImageDraw
from psd_tools import PSDImage
import split_parts as sp, clean_seams as cs, split_joints as J
BG = J.BG


def side(joints, j, n):
    """All parts that move with the child of joint j."""
    e = [(k["back"], k["front"]) for k in joints if k is not j]; got = {j["child"]}; grow = True; other = j["back"] if j["child"] == j["front"] else j["front"]
    while grow:
        grow = False
        for x, y in e:
            for u, v in ((x, y), (y, x)):
                if u in got and v not in got and v != other: got.add(v); grow = True
    return got


def over(Ls):
    o = np.zeros(Ls[0].shape, np.float32)
    for L in Ls: a = L[..., 3:] / 255.; o[..., :3] = o[..., :3] * (1 - a) + L[..., :3] * a; o[..., 3:] = o[..., 3:] * (1 - a) + 255 * a
    return o


def check(ps, joints, out):
    """Turn each joint through its range. gap = see-through inside the joint circle; loose = hidden paint showing outside circle and limb."""
    rows = []; bad = 0
    for j in joints:
        lo, hi = next((v for k, v in J.RANGE.items() if k in j["name"].lower()), (-15, 15)); j["range"] = (lo, hi)
        if not j["limb"]: continue
        c = j["cell"]; h, w = c["im"].shape[:2]; r = int(j["r"]); x, y = [int(round(t)) for t in j["p"]]; R = int(3.2 * r) + 6; sl = np.s_[max(y - R, 0):y + R, max(x - R, c["x"]):min(x + R, c["x"] + w)]; p = (j["p"][0] - sl[1].start, j["p"][1] - sl[0].start)
        mv = side(joints, j, len(ps)); ids = [k for k in range(len(ps)) if ps[k]["cell"] is c]; two = (j["back"], j["front"]); tiles = []; worst = [0, 0]
        for a in np.linspace(lo, hi, 7):
            T = {k: J.turn(out[k][sl], p, a) if k in mv else out[k][sl] for k in ids}; o = over([T[k] for k in two]); circ = J.disk(p, r - 1.5, o.shape[:2]); gap = int((circ & (o[..., 3] < 200)).sum())
            hid = (ps[j["back"]]["h"] & ps[j["front"]]["m"])[sl].astype(np.uint8); run = j["run"][sl].astype(np.uint8)
            if j["back"] in mv: M = cv2.getRotationMatrix2D(p, a, 1); hid, run = [cv2.warpAffine(q, M, (q.shape[1], q.shape[0]), flags=cv2.INTER_NEAREST) for q in (hid, run)]
            loose = int(((hid > 0) & (T[j["front"]][..., 3] < 60) & (cv2.dilate(run, J.el(2)) == 0)).sum()); worst = [max(worst[0], gap), max(worst[1], loose)]
            i = J.flat(over([T[k] for k in ids]).astype(np.uint8)); tiles.append((a, i))
        bad += worst[0] > 0; print(f"{c['name']}/{j['name']}: turned {lo}..{hi} deg | see-through pixels in the joint: {worst[0]} | hidden paint showing outside the round end: {worst[1]}"); rows.append((f"{c['name']} {j['name']}", tiles)); j["test"] = worst
    return rows, bad


def font(s=18): return sp.korean_font(s)


def joint_board(rows, path, T=210):
    B = Image.new("RGB", (7 * (T + 4), max(len(rows), 1) * (T + 28)), (245, 245, 245)); d = ImageDraw.Draw(B)
    for k, (n, t) in enumerate(rows):
        for i, (a, im) in enumerate(t): s = T / max(im.shape[:2]); q = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC); B.paste(Image.fromarray(q[..., ::-1].copy()), (i * (T + 4), k * (T + 28) + 26)); d.text((i * (T + 4) + 4, k * (T + 28)), (n + " " if not i else "") + f"{a:+.0f}°", font=font(16), fill=0)
    B.save(path)


def part_board(ps, out, path, T=230, cols=8):
    B = Image.new("RGB", (cols * T, -(-len(ps) // cols) * (T + 24)), (245, 245, 245)); d = ImageDraw.Draw(B)
    for k, (p, L) in enumerate(zip(ps, out)):
        y, x = np.where(L[..., 3] > 0)
        if not len(y): continue
        sl = np.s_[y.min():y.max() + 1, x.min():x.max() + 1]; i = J.flat(L[sl]); s = min((T - 8) / max(i.shape[:2]), 4); i = cv2.resize(i, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC); e = cv2.resize(p["h"][sl].astype(np.uint8), (i.shape[1], i.shape[0]), interpolation=cv2.INTER_NEAREST); cn, _ = cv2.findContours(e, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(i, cn, -1, (255, 0, 255), 1)
        t = Image.new("RGB", (T - 4, T - 4), BG[::-1]); t.paste(Image.fromarray(i[..., ::-1].copy()), (2, 2)); B.paste(t, (k % cols * T, k // cols * (T + 24) + 22)); d.text((k % cols * T + 3, k // cols * (T + 24)), p["name"], font=font(15), fill=0)
    B.save(path)


def run(a, stem, work, L, size, cell, M, C, ps, joints, lab, big, B, sh, models, new):
    if new > a.max_images: sp.die(f"{new} new images are needed but --max-images is {a.max_images}. Tell the user the number first, then raise it.")
    with ThreadPoolExecutor(4) as ex: jobs = {(n, m): ex.submit(sp.generate, work, n, m, G, ce, big) for n, (G, ce) in enumerate(sh) for m in models}
    fills = {}; cand = []; pick = dict(x.split("=") for x in a.pick); H, W = lab.shape
    for n, (G, ce) in enumerate(sh):
        for p, box, pos in ce:
            r = [(m,) + sp.fit(jobs[n, m].result(), p, box, pos, big) for m in models if jobs[n, m].result()]
            if not r: print("no painting for", p["name"], "(plain colour is used)"); continue
            b = next((t for t in r if t[0] == pick.get(p["name"])), None) or min(r, key=lambda t: t[1]); cand.append((p, box, r, b[0])); x0, y0, x1, y1 = box; f = np.zeros(big.shape, np.float32); al = np.zeros(big.shape[:2], np.float32); f[y0:y1, x0:x1] = b[2] * b[3][..., None]; al[y0:y1, x0:x1] = b[3]
            a1 = cv2.resize(al, (W, H), interpolation=cv2.INTER_AREA); f1 = cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA) / np.maximum(a1, 1e-3)[..., None]; fills[p["name"]] = (f1, a1); print(p["name"], "uses", b[0], {t[0]: round(t[1], 1) for t in r})
    sp.compare(cand, big, f"{a.out}/{stem}_candidates.png", 240)
    out = J.paint(ps, M, lab, fills, a.ed.get("plain", [])); rows, bad = check(ps, joints, out); print("joints with a see-through spot:", bad)
    o = over(out); vis = M[..., 3] == 255; df = np.abs(o[..., :3] - M[..., :3])[vis].max(-1) if vis.any() else np.zeros(1); print("change of the picture when the new parts lie in place: largest %d, pixels over 16: %d of %d" % (df.max(), (df > 16).sum(), vis.sum()))
    joint_board(rows, f"{a.out}/{stem}_joints.png"); part_board(ps, out, f"{a.out}/{stem}_parts.png")
    psd = PSDImage.new("RGB", size, color=(255, 255, 255)); os.makedirs(a.out + "/PNG", exist_ok=True); full = []; info = dict(picture=size, note="pivot = pixels from the top left of the picture", parts=[], joints=[])
    for i, (n, im) in enumerate(L):
        c = next((c for c in cell if c["i"] == i), None); todo = [(n, im)] if c is None else []
        if c is not None:
            x0, y0, x1, y1 = c["box"]
            for k, p in enumerate(ps):
                if p["cell"] is c: q = np.zeros(im.shape, np.uint8); q[y0:y1, x0:x1] = out[k][:y1 - y0, c["x"]:c["x"] + x1 - x0]; todo.append((p["name"], q))
        for nm, q in todo:
            y, x = np.where(q[..., 3] > 0)
            if not len(y): continue
            t = q[y.min():y.max() + 1, x.min():x.max() + 1]; sp.add_layer(psd, Image.fromarray(cv2.cvtColor(t, cv2.COLOR_BGRA2RGBA)), nm, int(y.min()), int(x.min())); sp.wr(f"{a.out}/PNG/{nm}.png", t); full.append((nm, q)); info["parts"].append(dict(name=nm, x=int(x.min()), y=int(y.min()), w=t.shape[1], h=t.shape[0]))
    f = f"{a.out}/{stem}_joints.psd"; psd.save(f); back = list(PSDImage.open(f)); print("PSD layers read back:", len(back), "| all with real transparency:", all(np.asarray(l.topil().convert("RGBA"))[..., 3].min() == 0 and not l.has_mask() for l in back))
    top = lambda c, v: [round(v[0] - c["x"] + c["box"][0], 1), round(v[1] + c["box"][1], 1)]
    for j in joints: info["joints"].append(dict(name=f"{j['cell']['name']}_{j['name']}", back=ps[j["back"]]["name"], front=ps[j["front"]]["name"], child=ps[j["child"]]["name"], pivot=top(j["cell"], j["p"]), round_end_radius=round(j["r"], 1), tested_range=j["range"] if j["limb"] else None))
    for c in cell: info["joints"].append(dict(name=c["name"] + "_root", child=c["name"], pivot=top(c, c["root"])))
    rows += roots(full, L, cell, info); joint_board(rows, f"{a.out}/{stem}_joints.png")
    sp.wr(f"{work}/diff.png", ((np.abs(over([q for _, q in full])[..., :3] - over([q for _, q in L])[..., :3]).max(-1) > 16) * 255).astype(np.uint8)); d0 = np.abs(over([q for _, q in full])[..., :3] - over([q for _, q in L])[..., :3]).max(-1); print("whole character, new parts against the old picture: pixels changed by more than 16:", int((d0 > 16).sum()), "of", int((over([q for _, q in L])[..., 3] > 0).sum()))
    json.dump(info, open(f"{a.out}/{stem}_pivots.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1); poses(full, ps, joints, cell, info, f"{a.out}/{stem}_poses.png"); print("done:", os.path.abspath(a.out))


def roots(full, L, cell, info):
    """Turn whole limbs at hip and shoulder against the body and count holes that open up inside the character."""
    rows = []; shut = lambda o: cv2.connectedComponentsWithStats((o[..., 3] < 128).astype(np.uint8), connectivity=4)
    for c in cell:
        k = "hip" if c["name"].lower().startswith("leg") else "shoulder" if c["name"].lower().startswith("arm") else "neck" if c["name"].lower().startswith("head") else None
        if not k: continue
        p = tuple(next(j["pivot"] for j in info["joints"] if j["name"] == c["name"] + "_root")); lo, hi = J.RANGE[k]; R = 75 if k != "neck" else 130; x, y = [int(t) for t in p]; G = 170; x0, y0 = max(x - G, 0), max(y - G, 0); near = [(n, q[y0:y + G, x0:x + G]) for n, q in full]; p = (p[0] - x0, p[1] - y0); x, y = x - x0, y - y0; H, W = near[0][1].shape[:2]; sl = np.s_[max(y - R, 0):min(y + R, H), max(x - R, 0):min(x + R, W)]; tiles = []; base = None; worst = 0
        for a in [0] + list(np.linspace(lo, hi, 7)):
            o = over([J.turn(q, p, a * (.5 if n.endswith('_shoulder') else 1)) if n.startswith(c["name"]) else q for n, q in near]); n, l, st, _ = shut(o); h = sum(st[u, 4] for u in range(1, n) if 3 <= st[u, 4] < 400 and np.hypot(*(np.argwhere(l == u).mean(0) - [y, x])) < 45)
            if base is None: base = h; continue
            worst = max(worst, h - base); tiles.append((a, J.flat(np.clip(o[sl], 0, 255).astype(np.uint8))))
        print(f"{c['name']}/{k}: turned {lo}..{hi} deg against the body | new small holes: {worst} px"); rows.append((f"{c['name']} {k}", tiles))
    return rows


def poses(full, ps, joints, cell, info, path):
    """The whole character: rest and two bent poses, limbs turned at hip/shoulder and at every inner joint."""
    piv = {j["name"]: j["pivot"] for j in info["joints"]}; par = {}
    for j in joints:
        if j["limb"]: par.setdefault(j["cell"]["name"], []).append(j)
    P = [("그대로", {}), ("굽힌 자세 1", dict(hip=(25, -25), knee=(-45, 40), ankle=(12, -12), shoulder=(-25, 25), elbow=(-40, 45), wrist=(-15, 20))), ("굽힌 자세 2", dict(hip=(-22, 22), knee=(40, -50), ankle=(-12, 12), shoulder=(30, -35), elbow=(45, -50), wrist=(20, -20)))]; ims = []
    for t, q in P:
        Ls = []
        for nm, im in full:
            i = im; c = next((c for c in cell if nm.startswith(c["name"])), None); s = 0 if c is not None and c["name"].endswith("_R") else 1
            if q and c is not None and c["name"].lower().startswith(("arm", "leg")):
                k = next(k for k, p in enumerate(ps) if p["name"] == nm); Mx = np.eye(3); chain = []
                for j in par.get(c["name"], []):
                    a = next((v[s] for n, v in q.items() if n in j["name"].lower()), 0)
                    if "shoulder" not in j["name"].lower() and k in side(joints, j, len(ps)): chain.append((len(side(joints, j, len(ps))), piv[f"{c['name']}_{j['name']}"], a))
                chain = [(99, piv[c["name"] + "_root"], q["hip" if c["name"].lower().startswith("leg") else "shoulder"][s] * (.5 if nm.endswith("_shoulder") else 1))] + sorted(chain, key=lambda v: -v[0])
                for _, pv, a in chain: Mx = Mx @ np.vstack([cv2.getRotationMatrix2D(tuple(pv), a, 1), [0, 0, 1]])
                f = im.astype(np.float32); f[..., :3] *= f[..., 3:] / 255; f = cv2.warpAffine(f, Mx[:2], (im.shape[1], im.shape[0])); f[..., :3] /= np.maximum(f[..., 3:] / 255, 1e-3); i = np.clip(f, 0, 255).astype(np.uint8)
            Ls.append(i)
        ims.append((t, J.flat(np.clip(over(Ls), 0, 255).astype(np.uint8))))
    a = over([f for _, f in full])[..., 3] > 0; y, x = np.where(a); g = 40; sl = np.s_[max(y.min() - g, 0):y.max() + g, max(x.min() - g, 0):x.max() + g]; ims = [(t, i[sl]) for t, i in ims]; h, w = ims[0][1].shape[:2]; B = Image.new("RGB", (3 * (w + 6), h + 30), (245, 245, 245)); d = ImageDraw.Draw(B)
    for k, (t, i) in enumerate(ims): B.paste(Image.fromarray(i[..., ::-1].copy()), (k * (w + 6), 30)); d.text((k * (w + 6) + 5, 2), t, font=font(20), fill=0)
    B.save(path)

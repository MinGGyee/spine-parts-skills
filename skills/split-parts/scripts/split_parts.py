"""Split one character picture into bone-animation parts and paint the hidden areas.
Uses the ChatGPT login of Codex and the Google login of Antigravity CLI (agy). No API keys.
With --models claude neither is used: Claude writes the coordinates and the hidden areas get computed flat colours.
Every paid step is cached in the work folder, so running again does not spend quota twice."""
import argparse, glob, json, os, re, shutil, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
from psd_tools import PSDImage

SIX = """- head: all hair, face, ears, headwear
- torso: neck, scarf, chest, belts, pouches, skirt, hips, cape, backpack
- arm_R: shoulder armour, sleeve, glove, hand AND anything held in it
- arm_L: shoulder armour, sleeve, glove, hand AND anything held in it
- leg_R: trouser leg, shoe
- leg_L: trouser leg, shoe"""
FINE = """about 35-50 parts, one per thing that moves on its own: weapon; each arm split into upperarm, lowerarm, hand; shoulder armour; chest; belt; pouches; skirt pieces; pelvis; each leg split into thigh, calf, foot; scarf; cape; bare face with ear; each eye; each eyebrow; mouth; back hair as one mass; every front, side and top hair lock that has its own tip. Name them like hair_bk_01, hair_ft_01, hair_R_01, face_01, eye_L_01, upperarm_R_01, lowerarm_R_01, hand_R_01, thigh_L_01, calf_L_01, weapon_01."""
REGIONS = """
No image model will paint the hidden areas; they get flat colours that you choose. For every part that has a hidden area add
"regions":[{"poly":null,"src":[[x0,y0,x1,y1]]},{"poly":[[x,y],...],"src":[[x0,y0,x1,y1]]}]
- "src": boxes on clean, lit, visible pixels whose colour this material has. Avoid outlines and deep shadow. They are read from the same part; add "any":true to read them from any part (a neck may take the colour of the face).
- "poly": where the material goes, null for the whole hidden area. Later entries lie on top of earlier ones and get a dark line around them.
Leave "regions" out for the frontmost part and for slivers that never show. Keep the legs overlapping at the crotch, or a gap opens when they spread.
"""
SW, SH, COLS, ROWS = 1536, 1024, 3, 2
RULE = "Work only inside the current directory. Do not open, search or read anything outside it, and do not generate images. You may use local Python (cv2, numpy, PIL) to crop, zoom, draw over the picture and check.\n"


def korean_font(size):
    """Windows, macOS and Linux fonts that can write Korean; the plain built-in font when there is none."""
    for f in ("C:/Windows/Fonts/malgun.ttf", "/System/Library/Fonts/AppleSDGothicNeo.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"):
        try: return ImageFont.truetype(f, size)
        except OSError: pass
    return ImageFont.load_default()


CLAUDE_ONLY = False  # set by --models claude


def die(m): sys.exit("STOP: " + m)
def rd(p, f=-1): return cv2.imdecode(np.fromfile(p, np.uint8), f)
def wr(p, im): cv2.imencode(os.path.splitext(p)[1], im)[1].tofile(p)


# ---------- the two subscription tools ----------
def codex_exe():
    c = glob.glob(os.path.join(os.environ.get("LOCALAPPDATA", ""), "OpenAI/Codex/bin/*/codex.exe"))
    p = max(c, key=os.path.getmtime) if c else shutil.which("codex")
    return p or die("codex not found")


def quota(limit):
    """Refuse to start when GPT credits could be spent or a plan limit is nearly used up."""
    fs = sorted(glob.glob(os.path.expanduser("~/.codex/sessions/**/*.jsonl"), recursive=True), key=os.path.getmtime)[-5:]
    last = None
    for f in fs:
        for m in re.finditer(r'"rate_limits":(\{.*?"plan_type":"[^"]*")', open(f, encoding="utf-8", errors="ignore").read()): last = m.group(1)
    if last:
        used = [float(x) for x in re.findall(r'"used_percent":([\d.]+)', last)]
        print("GPT used % (short window, week), as of the last run:", used)
        if '"has_credits":true' in last: die("this ChatGPT account holds credits that could be spent after the limit. Ask the user first, then use --allow-credits.")
        if used and max(used) >= limit: die(f"GPT limit is {max(used)}% used. Ask the user first, then use --quota-stop 101.")
    else: print("GPT usage unknown (no earlier Codex run found)")
    try:
        t = subprocess.run(["agy", "usage"], capture_output=True, text=True, encoding="utf-8", timeout=40).stdout
        left = [int(x) for x in re.findall(r"Gemini Models\t.*?Remaining\t(\d+)%", t)]
        print("Gemini left % (week, short window):", left)
        if left and min(left) <= 100 - limit: die(f"only {min(left)}% of the Gemini limit is left. Ask the user first.")
    except (OSError, subprocess.TimeoutExpired): print("Gemini usage unknown")


def codex(d, prompt, images, effort, timeout):
    a = [codex_exe(), "exec", "--skip-git-repo-check", "-s", "workspace-write", "-c", f"model_reasoning_effort={effort}"]
    for i in images: a += ["-i", i]
    with open(d + "/log.txt", "w", encoding="utf-8") as log:
        try: r = subprocess.run(a + ["-"], input=prompt, text=True, encoding="utf-8", cwd=d, stdout=log, stderr=log, timeout=timeout).returncode
        except subprocess.TimeoutExpired: r = "timeout"
    if r != 0: print(f"codex ended with {r}, see {d}/log.txt")


def ask_json(d, prompt, effort, timeout):
    if CLAUDE_ONLY and not os.path.exists(d + "/result.json"):
        open(d + "/task.txt", "w", encoding="utf-8").write(prompt); print(f"CLAUDE: look at {d}/image.png, do what {d}/task.txt says, then run the same command again."); sys.exit(3)
    if not os.path.exists(d + "/result.json"): codex(d, prompt, ["image.png"], effort, timeout)
    if not os.path.exists(d + "/result.json"): die(f"GPT gave no result.json, see {d}/log.txt")
    return json.load(open(d + "/result.json", encoding="utf-8"))


# ---------- picture, target, masks ----------
def flood(im, tol=8):
    h, w = im.shape[:2]; m = np.zeros((h + 2, w + 2), np.uint8)
    for p in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)):
        if not m[p[1] + 1, p[0] + 1]: cv2.floodFill(im.copy(), m, p, 0, (tol,) * 3, (tol,) * 3, 4 | cv2.FLOODFILL_MASK_ONLY | (255 << 8) | cv2.FLOODFILL_FIXED_RANGE)
    return m[1:-1, 1:-1] > 0


def prepare(path, work, bbox):
    im = rd(path)
    if im is None: die("cannot read " + path)
    if im.ndim == 2: im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    H, W = im.shape[:2]; alpha = im.shape[2] == 4 and (im[..., 3] < 20).mean() > .05
    if alpha and not bbox:
        _, l, st, _ = cv2.connectedComponentsWithStats((im[..., 3] > 20).astype(np.uint8)); k = 1 + st[1:, 4].argmax(); x, y, w, h = st[k][:4]
        big = np.sort(st[1:, 4])
        if len(big) < 2 or big[-2] < .1 * big[-1]: im = im.copy(); im[l != k] = 0; bbox = (x, y, x + w, y + h)
    if not bbox:
        d = work + "/find"; os.makedirs(d, exist_ok=True); v = im[..., :3].copy()
        if alpha: a = im[..., 3:] / 255.; v = (v * a + 255 * (1 - a)).astype(np.uint8)
        wr(d + "/image.png", v)
        r = ask_json(d, RULE + f"image.png ({W}x{H}) may show one or several drawings. Find the single LARGEST drawing of a full character, including what it holds and wears, and ignore all other drawings, effect marks, shadows and decorations. Write result.json: {{\"drawings\":<count of character drawings>,\"bbox\":[x0,y0,x1,y1]}} in pixels of image.png. Finish by replying DONE.", "low", 240)
        bbox = r["bbox"]; print("largest of", r.get("drawings"), "character drawings at", bbox)
    x0, y0, x1, y1 = [int(v) for v in bbox]; x0, y0, x1, y1 = max(x0 - 10, 0), max(y0 - 10, 0), min(x1 + 10, W), min(y1 + 10, H)
    c = im[y0:y1, x0:x1]
    if alpha: a = c[..., 3:] / 255.; view = (c[..., :3] * a + 255 * (1 - a)).astype(np.uint8); fg = c[..., 3] > 0
    else: c = c[..., :3]; view = c; fg = None
    s = max(1, min(3, round(1500 / max(c.shape[:2]))))
    return dict(im=c, alpha=alpha, fg=fg, view=view, box=(x0, y0, x1, y1), size=(W, H), s=s, bgmask=None if alpha else flood(im[..., :3])[y0:y1, x0:x1])


def nearest(lab, area):
    miss = area & (lab == 0)
    if not miss.any() or not (lab > 0).any(): return lab
    _, ix = cv2.distanceTransformWithLabels((lab == 0).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    lut = np.zeros(ix.max() + 1, np.int32); lut[ix[lab > 0]] = lab[lab > 0]
    return np.where(miss, lut[ix], lab)


def tidy(lab, fg, n):
    """Smooth borders between parts, then hand thin slivers and crumbs to the part next to them."""
    best = np.zeros(lab.shape, np.float32); out = np.zeros_like(lab)
    for i in range(1, n + 1):
        b = cv2.GaussianBlur((lab == i).astype(np.float32), (0, 0), 2.5); u = b > best; out[u] = i; best[u] = b[u]
    out[~fg] = 0; lab = nearest(out, fg); K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)); moved = 0
    for i in range(1, n + 1):
        m = (lab == i).astype(np.uint8)
        if not m.any(): continue
        body = cv2.morphologyEx(m, cv2.MORPH_OPEN, K); cn, cl, st, _ = cv2.connectedComponentsWithStats(body)
        if cn > 1:
            for k in range(1, cn):
                if st[k, 4] < .01 * m.sum(): body[cl == k] = 0
        if not body.any(): continue
        far = cv2.distanceTransform((body == 0).astype(np.uint8), cv2.DIST_L2, 5); cn, cl = cv2.connectedComponents((m > 0).astype(np.uint8) * (body == 0).astype(np.uint8))
        for k in range(1, cn):
            q = cl == k; ring = cv2.dilate(q.astype(np.uint8), np.ones((3, 3))) > 0; o = lab[ring & ~q]; o = o[(o > 0) & (o != i)]
            if far[q].max() > 12 and len(o) > .25 * ring.sum() ** .5 and len(o): lab[q] = np.bincount(o).argmax(); moved += int(q.sum())
    print("sliver pixels moved to a neighbour:", moved)
    return lab


def segment(P, work, spec):
    d = work + "/parts"; os.makedirs(d, exist_ok=True); s = P["s"]; big = cv2.resize(P["view"], None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC); H, W = big.shape[:2]; wr(d + "/image.png", big)
    pr = RULE + f"""image.png ({W}x{H}) shows one character (ignore any other drawing at the edges, effect marks and ground shadow). Cut it into parts for 2D bone animation in Spine. Right/left (_R/_L) means the character's own right/left. Parts:
{spec}
For every part give:
- "visible": polygon(s) of its visible pixels, following the drawn outline closely (the outline belongs to the part in front), 20-90 points. Together they cover the whole character with no gaps.
- "full": ONE polygon of the complete shape the part would have if no other part covered it: heads keep the whole jaw or skull, the neck rises inside the head, limbs continue past the joint to a rounded end, back hair and hips are whole masses, held things continue through the hand.
- "fill": one sentence saying what belongs in the hidden area (material, colour) and what must not be drawn there.
- "z": unique integer, larger is nearer the viewer.
Zoom in on the joints. Overlay the polygons once and correct any that miss.
Write result.json: {{"parts":[{{"name":"...","z":1,"fill":"...","visible":[[[x,y],...]],"full":[[x,y],...]}}]}}
Coordinates are pixels of image.png. Finish by replying DONE."""
    if CLAUDE_ONLY: pr += REGIONS
    ps = sorted(ask_json(d, pr, "medium", 560)["parts"], key=lambda p: p["z"])
    for p in ps: p["name"] = re.sub(r"[^\w-]", "_", p["name"])
    lab = np.zeros((H, W), np.int32)
    for i, p in enumerate(ps, 1):
        for q in p["visible"]:
            if len(q) > 2: cv2.fillPoly(lab, [np.array(q, np.int32)], i)
    if P["alpha"]: fg = cv2.resize(P["fg"].astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
    else:
        nb = cv2.resize((~P["bgmask"]).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
        fg = nb & (cv2.dilate((lab > 0).astype(np.uint8), np.ones((4 * s + 1,) * 2)) > 0)
    print("parts", len(ps), "| character pixels left uncovered: %.1f%%" % (100 * (fg & (lab == 0)).sum() / fg.sum()))
    lab[~fg] = 0; lab = tidy(nearest(lab, fg), fg, len(ps))
    for i, p in enumerate(ps, 1):
        f = np.zeros((H, W), np.uint8); cv2.fillPoly(f, [np.array(smooth(p["full"]) if CLAUDE_ONLY else p["full"], np.int32)], 1); p["m"] = lab == i; p["h"] = (f > 0) & (lab > i)
        if not p["m"].any(): print("warning: no visible pixels for", p["name"])
    return ps, lab, big


# ---------- painting the hidden areas ----------
def sheets(ps, big, work):
    todo = [p for p in ps if p["m"].any() and p["h"].sum() > max(60, .003 * p["m"].sum())]; out = []
    for n in range(0, len(todo), COLS * ROWS):
        G = np.zeros((SH, SW, 3), np.uint8); G[:] = (0, 255, 0); cell = []; cw, ch = SW // COLS, SH // ROWS
        for k, p in enumerate(todo[n:n + COLS * ROWS]):
            m, h = p["m"], p["h"]; ys, xs = np.where(m | h); a, b, c, d = max(xs.min() - 6, 0), max(ys.min() - 6, 0), xs.max() + 7, ys.max() + 7
            c, d = min(c, m.shape[1]), min(d, m.shape[0]); s = min((cw - 40) / (c - a), (ch - 40) / (d - b), 2.5); w2, h2 = int((c - a) * s), int((d - b) * s)
            r = lambda q: cv2.resize(q[b:d, a:c].astype(np.uint8), (w2, h2), interpolation=cv2.INTER_NEAREST) > 0
            u = cv2.resize(big[b:d, a:c], (w2, h2), interpolation=cv2.INTER_CUBIC); u[~r(m)] = (0, 255, 0); u[r(h)] = (255, 0, 255)
            ox, oy = k % COLS * cw + (cw - w2) // 2, k // COLS * ch + (ch - h2) // 2; G[oy:oy + h2, ox:ox + w2] = u; cell.append((p, (a, b, c, d), (ox, oy, w2, h2)))
        out.append((G, cell))
    return out


def paint_prompt(cell):
    return "Edit the picture sheet.png. It shows separate parts of one cartoon character, in reading order (left to right, top row first):\n" + "\n".join(f"{i}. {p['name']}: {p.get('fill', '')}" for i, (p, _, _) in enumerate(cell, 1)) + """
Flat pure green (0,255,0) is empty background. Magenta (255,0,255) marks the area that was hidden behind another part: it is the maximum area you may paint. Replace all magenta: paint the missing continuation of the part there in the same colours, line weight, shading and style, with no visible seam, close it with the same dark outline, and turn any magenta left over beyond the natural shape into the same flat green.
Do not move, resize, redraw or recolour anything that is already drawn. Keep the exact canvas size, layout and positions. No text, no shadows, no new objects. character.png shows the whole character for reference only.
"""


def generate(work, n, model, G, cell, big):
    d = f"{work}/fill{n}_{model}"; os.makedirs(d, exist_ok=True); got = glob.glob(d + "/out.*")
    if got: return got[0]
    wr(d + "/sheet.png", G); wr(d + "/character.png", big); pr = paint_prompt(cell)
    if model == "gpt": codex(d, pr + "Use the built-in image_gen tool exactly ONCE (one image, no retries, no API key, no script fallback). Then copy the generated file to out.png in the current directory and reply DONE.", ["sheet.png", "character.png"], "low", 280)
    else:
        a = ["agy", "--settings", '{"useG1Credits":false}', "--sandbox", "-p", pr + "Use your generate_image tool exactly ONCE with sheet.png as the input image to edit, landscape 3:2. Do not run commands. Then reply with the full path of the generated file."]
        try: t = subprocess.run(a, cwd=d, capture_output=True, text=True, encoding="utf-8", errors="ignore", stdin=subprocess.DEVNULL, timeout=280); t = t.stdout + t.stderr
        except (subprocess.TimeoutExpired, OSError) as e: t = str(e)
        open(d + "/log.txt", "w", encoding="utf-8").write(t); f = re.findall(r"brain[\\/][0-9a-f-]+[\\/][\w.-]+\.(?:jpg|png|webp)", t)
        if f:
            p = os.path.join(os.path.expanduser("~/.gemini/antigravity-cli"), f[-1])
            if os.path.exists(p): shutil.copy(p, d + "/out" + os.path.splitext(p)[1])
    got = glob.glob(d + "/out.*"); print(model, "sheet", n, "ok" if got else f"FAILED, see {d}/log.txt"); return got[0] if got else None


def fit(gen, p, box, pos, big):
    """Line the painted part up with the original and return (score, colour, alpha) for its hidden area."""
    g = cv2.resize(rd(gen, 1), (SW, SH), interpolation=cv2.INTER_CUBIC); a, b, c, d = box; x, y, w, h = pos; q = 16; s = (c - a) / w
    g = cv2.copyMakeBorder(g, q, q, q, q, cv2.BORDER_CONSTANT, value=(0, 255, 0)); g = cv2.resize(g[y:y + h + 2 * q, x:x + w + 2 * q], None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    ref = big[b:d, a:c]; m, hid = p["m"][b:d, a:c], p["h"][b:d, a:c]; H, W = ref.shape[:2]; core = cv2.erode(m.astype(np.uint8), np.ones((5, 5))) * 255
    if not core.any(): core = m.astype(np.uint8) * 255
    M = np.float32([[1, 0, q * s], [0, 1, q * s]]); gray = lambda i: cv2.GaussianBlur(cv2.cvtColor(i, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.float32)
    warp = lambda M: cv2.warpAffine(g, M, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=(0, 255, 0)); err = lambda i: float(np.abs(i.astype(int) - ref)[core > 0].mean()); r = warp(M); e = err(r)
    try:
        _, M2 = cv2.findTransformECC(gray(ref), gray(g), M.copy(), cv2.MOTION_AFFINE, (3, 150, 1e-5), cv2.warpAffine(core, M, (g.shape[1], g.shape[0]), flags=cv2.INTER_NEAREST), 5); r2 = warp(M2)
        if err(r2) < e: r, e = r2, err(r2)
    except cv2.error: pass
    f = r.astype(float); al = np.clip(1 - (f[..., 1] - np.maximum(f[..., 0], f[..., 2]) - 25) / 110, 0, 1); al[(r[..., 0] > 200) & (r[..., 2] > 200) & (r[..., 1] < 90)] = 0
    f[..., 1] = np.minimum(f[..., 1], np.maximum(f[..., 0], f[..., 2]) + 6); f = np.clip(f + np.median((ref - f)[core > 0], axis=0), 0, 255)
    lb = lambda q: cv2.cvtColor(np.clip(q, 0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32); near = lambda q, r: cv2.dilate(q.astype(np.uint8), np.ones((r, r))) > 0
    A = hid & near(m, 21) & (al > .5); B = m & near(hid, 21); mean = lambda q, k: cv2.blur(np.where(k[..., None], lb(q), 0), (31, 31)) / np.maximum(cv2.blur(k.astype(np.float32), (31, 31)), 1e-3)[..., None]
    if A.sum() > 20 and B.sum() > 20: D = np.abs(mean(f, A) - mean(ref, B))[A].mean(0); seam = float(.3 * D[0] + 2 * (D[1] + D[2]))
    else: seam = 30.
    cover = float((al[hid] > .5).mean()); return seam + .3 * e + 40 * max(0, .4 - cover), f, al * hid


def smooth(poly, n=3):
    """Cut the corners of a polygon n times so that hidden shapes end in a round line."""
    for _ in range(n): poly = [q for a, b in zip(poly, poly[1:] + poly[:1]) for q in ([.75 * a[0] + .25 * b[0], .75 * a[1] + .25 * b[1]], [.25 * a[0] + .75 * b[0], .25 * a[1] + .75 * b[1]])]
    return poly


def flat_fill(p, big, T=8):
    """Fill the hidden area without an image model: colours spread from the sampled boxes, a dark outline, soft edge shading. No folds or patterns."""
    m, h = p["m"], p["h"]; H, W = m.shape; lit = big.max(2) >= 95; q = 8; sz = (max(W // q, 1), max(H // q, 1)); col = np.zeros((H, W, 3), np.float32); reg = np.zeros((H, W), np.uint8)
    def spread(src):
        k = cv2.resize(src.astype(np.float32), sz, interpolation=cv2.INTER_AREA); f = cv2.resize(big.astype(np.float32) * src[..., None], sz, interpolation=cv2.INTER_AREA); o = w = 0
        for sg, wt in ((12, 1), (30, .05), (90, .002), (300, 1e-5)): o = o + wt * cv2.GaussianBlur(f, (0, 0), sg / q); w = w + wt * cv2.GaussianBlur(k, (0, 0), sg / q)
        return cv2.resize(o / np.maximum(w, 1e-12)[..., None], (W, H), interpolation=cv2.INTER_CUBIC)
    for n, r in enumerate(p["regions"], 1):
        a = np.ones((H, W), np.uint8); b = np.zeros((H, W), bool)
        if r.get("poly"): a[:] = 0; cv2.fillPoly(a, [np.array(r["poly"], np.int32)], 1)
        for x0, y0, x1, y1 in r["src"]: b[int(y0):int(y1), int(x0):int(x1)] = True
        b &= m | bool(r.get("any")); b = b & lit if (b & lit).any() else b
        if not b.any(): print(f"warning: region {n} of {p['name']} has no source pixels, using the whole part"); b = m & lit if (m & lit).any() else m
        k = (a > 0) & h; col[k] = spread(b)[k]; reg[k] = n
    edge = lambda k, t: np.clip((t - cv2.distanceTransform(k.astype(np.uint8), cv2.DIST_L2, 5)) / 1.5 + .5, 0, 1)
    D = cv2.distanceTransform((m | h).astype(np.uint8), cv2.DIST_L2, 5); line = edge(m | h, T); dark = np.median(big[m & ~lit], axis=0) if (m & ~lit).any() else np.array([30, 30, 40])
    for n in range(2, len(p["regions"]) + 1):
        k = reg == n; near = cv2.dilate(((reg > 0) & ~k).astype(np.uint8), np.ones((2 * T + 1,) * 2)) > 0; line = np.maximum(line, edge(k, T * .6) * k * near)
    col = col * (1 - np.clip(1 - (D - T) / 22, 0, 1) * .18)[..., None]; col = col * (1 - line[..., None]) + dark * line[..., None]
    ys, xs = np.where(m | h); a, b, c, d = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1; return (a, b, c, d), col[b:d, a:c].astype(float), (h & (reg > 0))[b:d, a:c].astype(float)


# ---------- output ----------
def add_layer(psd, im, name, top, left):
    """Store real transparency. psd_tools' create_pixel_layer would turn it into a layer mask over black."""
    from psd_tools.api.layers import PixelLayer
    from psd_tools.constants import Compression
    rec, data = PixelLayer._build_layer_record_and_channels(im.convert("RGBA"), name, left, top, Compression.RLE, version=psd._record.header.version)
    l = PixelLayer(psd, rec, data)
    if l not in list(psd): psd.append(l)


def compare(cand, big, path, S=300):
    """One column per part, one row per model; the chosen one has a red frame."""
    if not cand: return
    n = max(len(c[2]) for c in cand); B = np.zeros((n * S, len(cand) * S, 3), np.uint8); B[:] = (150, 175, 150)
    for k, (p, (a, b, c, d), r, best) in enumerate(cand):
        for j, (m, _, f, al) in enumerate(r):
            i = np.zeros(f.shape); i[:] = (150, 175, 150); i = i * (1 - al[..., None]) + f * al[..., None]; q = p["m"][b:d, a:c]; i[q] = big[b:d, a:c][q]; s = min((S - 12) / i.shape[1], (S - 34) / i.shape[0]); i = cv2.resize(i.astype(np.uint8), None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            B[j * S + 28:j * S + 28 + i.shape[0], k * S + 6:k * S + 6 + i.shape[1]] = i; cv2.putText(B, f"{p['name']} {m}", (k * S + 6, j * S + 20), 0, .55, (0, 0, 0), 1, cv2.LINE_AA)
            if m == best: cv2.rectangle(B, (k * S + 2, j * S + 2), (k * S + S - 3, j * S + S - 3), (0, 0, 255), 2)
    wr(path, B)



def build(P, ps, lab2, fills, out, stem):
    h, w = P["im"].shape[:2]; s = P["s"]; n = len(ps); im = P["im"]
    lab = cv2.resize(lab2.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST).astype(np.int32); fg = P["fg"] if P["alpha"] else lab > 0
    lab[~fg] = 0; lab = nearest(lab, fg)
    if P["alpha"]: src = im.copy(); src[~fg] = 0
    else:  # take the background colour out of the outer edge
        src = np.dstack([im, np.where(fg, 255, 0).astype(np.uint8)]); bg = np.median(im[P["bgmask"]], axis=0) if P["bgmask"].any() else np.array([255.] * 3)
        inn = cv2.erode(fg.astype(np.uint8), np.ones((5, 5))); open_ = cv2.dilate(P["bgmask"].astype(np.uint8), np.ones((5, 5))) > 0; e = fg & (inn == 0) & open_
        _, ix = cv2.distanceTransformWithLabels((inn == 0).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL); lut = np.zeros((ix.max() + 1, 3)); lut[ix[inn > 0]] = im[inn > 0]
        F = lut[ix]; F = np.where((np.abs(im - bg).sum(2) > np.abs(F - bg).sum(2))[..., None], im, F); v = F - bg; al = np.clip(((im - bg) * v).sum(2) / np.maximum((v * v).sum(2), 1), 0, 1); src[e, :3] = F[e]; src[e, 3] = al[e] * 255
    layers = []
    for i, p in enumerate(ps, 1):
        L = np.zeros((h, w, 4), np.uint8)
        if p["name"] in fills:
            (a, b, c, d), f, al = fills[p["name"]]; C = np.zeros(lab2.shape + (3,)); A = np.zeros(lab2.shape); C[b:d, a:c] = f * al[..., None]; A[b:d, a:c] = al
            A1 = cv2.resize(A, (w, h), interpolation=cv2.INTER_AREA); C1 = cv2.resize(C, (w, h), interpolation=cv2.INTER_AREA) / np.maximum(A1, 1e-6)[..., None]; k = (lab > i) & (A1 > .05); L[k, :3] = np.clip(C1[k], 0, 255); L[k, 3] = A1[k] * 255
        k = lab == i; L[k] = src[k]; layers.append((p["name"], L))
    top = np.zeros((h, w, 4), int)
    for _, L in layers: top[L[..., 3] > 0] = L[L[..., 3] > 0]
    chk = (lab > 0) & (src[..., 3] == 255) if not P["alpha"] else fg; ref = im if P["alpha"] else np.dstack([im, np.full((h, w), 255, np.uint8)])
    if not P["alpha"]: chk &= ~e
    diff = int(np.abs(top - ref.astype(int))[chk].max()); outside = int(((top[..., 3] > 0) & ~fg).sum()); print("largest difference from the original pixels:", diff, "| pixels painted outside the character:", outside)
    psd = PSDImage.new("RGB", P["size"], color=(255, 255, 255)); X, Y = P["box"][:2]; os.makedirs(out + "/PNG", exist_ok=True)
    for nme, L in layers:
        y, x = np.where(L[..., 3] > 0)
        if not len(y): continue
        q = L[y.min():y.max() + 1, x.min():x.max() + 1]; add_layer(psd, Image.fromarray(cv2.cvtColor(q, cv2.COLOR_BGRA2RGBA)), nme, int(y.min() + Y), int(x.min() + X)); wr(f"{out}/PNG/{nme}.png", q)
    f = f"{out}/{stem}_parts.psd"; psd.save(f); back = list(PSDImage.open(f)); print("PSD layers read back:", len(back), "| all with real transparency:", all(np.asarray(l.topil().convert("RGBA"))[..., 3].min() == 0 and not l.has_mask() for l in back)); board(P, layers, lab, src, f"{out}/{stem}_preview.png")
    return diff


def board(P, layers, lab, src, path):
    h, w = lab.shape; BG = (150, 175, 150); N = [n for n, _ in layers]
    ft = korean_font(20)
    def comp(Ls):
        o = np.zeros((h, w, 3)); o[:] = BG
        for L in Ls: q = L[..., 3:] / 255.; o = o * (1 - q) + L[..., :3] * q
        return o.astype(np.uint8)
    pan = [("원본", comp([src])), ("파츠를 다시 겹친 모습", comp([L for _, L in layers]))]
    if "torso" in N:
        for t, sg in (("돌려 보기 1", 1), ("돌려 보기 2", -1)):
            o = []
            for k, (n, L) in enumerate(layers):
                dl = lambda i: cv2.dilate((lab == i).astype(np.uint8), np.ones((5, 5))); y, x = np.where(dl(k + 1) & dl(N.index("torso") + 1))
                if n != "torso" and len(x):
                    M = cv2.getRotationMatrix2D((float(x.mean()), float(y.mean())), sg * {"head": 8, "arm_R": 18, "arm_L": 20, "leg_R": -10, "leg_L": 10}.get(n, 6), 1); q = L.astype(np.float32); q[..., :3] *= q[..., 3:] / 255; q = cv2.warpAffine(q, M, (w, h)); q[..., :3] /= np.maximum(q[..., 3:] / 255, 1e-3); L = np.clip(q, 0, 255).astype(np.uint8)
                o.append(L)
            pan.append((t, comp(o)))
    H = 640; W = int(w * H / h); cols = 6 if len(layers) <= 12 else 10; bw = max(len(pan) * (W + 10), 1500); cw = bw // cols; rows = -(-len(layers) // cols); B = Image.new("RGB", (bw, H + 80 + rows * cw), (245, 245, 245)); d = ImageDraw.Draw(B)
    for k, (t, i) in enumerate(pan): d.text((k * (W + 10) + 5, 5), t, font=ft, fill=0); B.paste(Image.fromarray(i[..., ::-1]).resize((W, H)), (k * (W + 10), 34))
    d.text((5, H + 42), "분리된 파츠 (분홍 선 안쪽이 새로 채운 곳)", font=ft, fill=0)
    for k, (n, L) in enumerate(layers):
        y, x = np.where(L[..., 3] > 0)
        if not len(y): continue
        sl = np.s_[y.min():y.max() + 1, x.min():x.max() + 1]; i = comp([L])[sl]; s = min((cw - 14) / i.shape[1], (cw - 40) / i.shape[0], 2.5); i = cv2.resize(i, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        e = cv2.resize(((lab != k + 1) & (L[..., 3] > 40))[sl].astype(np.uint8), (i.shape[1], i.shape[0]), interpolation=cv2.INTER_NEAREST); cs, _ = cv2.findContours(e, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); i = i.copy(); cv2.drawContours(i, cs, -1, (255, 0, 255), 1)
        t = Image.new("RGB", (cw - 5, cw - 5), BG[::-1]); t.paste(Image.fromarray(i[..., ::-1]), ((cw - 5 - i.shape[1]) // 2, 30)); ImageDraw.Draw(t).text((5, 2), n, font=ft, fill=0); B.paste(t, (k % cols * cw, H + 76 + k // cols * cw))
    B.save(path)


def main():
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True); ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("image"); ap.add_argument("--out", required=True); ap.add_argument("--parts", default="six", help="six, fine, or a text file that lists the parts")
    ap.add_argument("--bbox", type=int, nargs=4, help="x0 y0 x1 y1 of the character, skips the search"); ap.add_argument("--models", default="gpt,gemini", help="gpt,gemini / gpt / gemini, or claude for no other AI: Claude writes the coordinates, hidden areas get flat colours"); ap.add_argument("--max-images", type=int, default=2)
    ap.add_argument("--pick", nargs="*", default=[], metavar="PART=MODEL", help="overrule the automatic choice, e.g. leg_R=gpt torso=gemini")
    ap.add_argument("--stage", choices=["mask", "all"], default="all", help="mask stops before any image is generated"); ap.add_argument("--work"); ap.add_argument("--no-clean", action="store_true", help="skip the border cleaning step"); ap.add_argument("--quota-stop", type=float, default=90); ap.add_argument("--allow-credits", action="store_true")
    a = ap.parse_args(); stem = os.path.splitext(os.path.basename(a.image))[0]; spec = {"six": "exactly these 6 big parts:\n" + SIX, "fine": FINE}.get(a.parts) or open(a.parts, encoding="utf-8").read()
    tag = a.parts if a.parts in ("six", "fine") else os.path.splitext(os.path.basename(a.parts))[0]; work = os.path.abspath(a.work or os.path.join(tempfile.gettempdir(), "split_parts", f"{stem}_{tag}")); os.makedirs(work, exist_ok=True); os.makedirs(a.out, exist_ok=True); print("work folder:", work)
    global CLAUDE_ONLY
    if "claude" in a.models and a.models != "claude": die("--models claude cannot be combined with gpt or gemini")
    CLAUDE_ONLY = a.models == "claude"
    if not a.allow_credits and not CLAUDE_ONLY: quota(a.quota_stop)
    P = prepare(a.image, work, a.bbox); ps, lab, big = segment(P, work, spec); sh = [] if CLAUDE_ONLY else sheets(ps, big, work); models = a.models.split(","); need = len(sh) * len(models); made = lambda n, m: bool(glob.glob(f"{work}/fill{n}_{m}/out.*"))
    rng = np.random.RandomState(4); C = rng.randint(40, 255, (len(ps) + 1, 3)); v = (big * .45 + C[lab] * .55).astype(np.uint8); v[lab == 0] = big[lab == 0]; wr(f"{a.out}/{stem}_mask.png", v)
    print("parts:", ", ".join(p["name"] for p in ps)); print(f"fill sheets: {len(sh)}, images needed: {need}")
    if a.stage == "mask": return
    new = sum(not made(n, m) for n in range(len(sh)) for m in models)
    if new > a.max_images: die(f"{new} new images are needed but --max-images is {a.max_images}. Ask the user, raise it, or use one model with --models.")
    with ThreadPoolExecutor(4) as ex: jobs = {(n, m): ex.submit(generate, work, n, m, G, cell, big) for n, (G, cell) in enumerate(sh) for m in models}
    fills, cand = {}, []; pick = dict(x.split('=') for x in a.pick)
    for n, (G, cell) in enumerate(sh):
        for p, box, pos in cell:
            r = [(m,) + fit(jobs[n, m].result(), p, box, pos, big) for m in models if jobs[n, m].result()]
            if not r: print("no fill for", p["name"]); continue
            b = next((t for t in r if t[0] == pick.get(p["name"])), None) or min(r, key=lambda t: t[1]); cand.append((p, box, r, b[0])); fills[p["name"]] = (box, b[2], b[3]); print(p["name"], "uses", b[0], "| scores (lower is better)", {t[0]: round(t[1], 1) for t in r})
    if CLAUDE_ONLY:
        for p in ps:
            if p["m"].any() and p["h"].sum() > 60:
                if p.get("regions"): fills[p["name"]] = flat_fill(p, big)
                else: print("left empty (no regions given):", p["name"], int(p["h"].sum()), "hidden pixels")
    compare(cand, big, f"{a.out}/{stem}_candidates.png"); build(P, ps, lab, fills, a.out, stem)
    tool = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../clean-seams/scripts/clean_seams.py")
    if a.no_clean or not os.path.exists(tool): print("border cleaning skipped")
    elif subprocess.run([sys.executable, tool, f"{a.out}/{stem}_parts.psd", "--out", f"{a.out}/clean"]).returncode: print("border cleaning FAILED; the uncleaned PSD is still usable")
    lost = sorted({m for (n, m), j in jobs.items() if not j.result()})
    if lost: print("NOTE: no picture from", ", ".join(lost), "- the result uses only what the other model painted, or is empty there. See log.txt in the fill folders of", work)
    print("done:", os.path.abspath(a.out))


if __name__ == "__main__": main()

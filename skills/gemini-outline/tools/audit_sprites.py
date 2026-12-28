"""Scores how rough the outline of every part PNG is and draws contact sheets. Reads the PNGs only.
Usage: python audit_sprites.py PNG_FOLDER --out RESULT_FOLDER"""
import argparse
import os
import glob
import math
import numpy as np
import cv2
from PIL import Image, ImageDraw

NO_OUTLINE_PARTS = {
    "eye_L.png", "eye_R.png", "brow_L.png", "brow_R.png",
    "mouth.png", "face_shadow.png"
}

def analyze_sprite(path):
    name = os.path.basename(path)
    img = Image.open(path).convert("RGBA")
    arr = np.array(img)
    h, w = arr.shape[:2]
    r, g, b, a = arr[:, :, 0].astype(np.float32), arr[:, :, 1].astype(np.float32), arr[:, :, 2].astype(np.float32), arr[:, :, 3]

    mask = (a > 20).astype(np.uint8)
    total_px = int(mask.sum())
    if total_px == 0:
        return {"name": name, "w": w, "h": h, "score": 0.0}

    # 1. Connected components: separate meaningful fragments (>=5px) vs tiny dust (1-4px)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    areas = sorted([int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, num_labels)], reverse=True)
    main_area = areas[0] if areas else 0
    frag_areas = [ar for ar in areas[1:] if 5 <= ar < max(300, int(main_area * 0.1))]
    dust_areas = [ar for ar in areas[1:] if ar < 5]

    # 2. Dark outline mask (reddish-brown or dark linework)
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    is_dark = ((lum < 105) & (a > 120)).astype(np.uint8)
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    near_dark = cv2.dilate(is_dark, k_dil)

    # 3. External contour analysis: missing outline % + high-frequency jaggedness + local dark-line thickness variation
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    edge_pts = 0
    missing_pts = 0
    jagged_vals = []
    thickness_vals = []

    # Distance from non-dark interior to measure approximate outline thickness
    non_dark_in = ((mask > 0) & (is_dark == 0)).astype(np.uint8)
    dist_to_interior = cv2.distanceTransform(1 - non_dark_in, cv2.DIST_L2, 3)

    for cnt in contours:
        if cv2.contourArea(cnt) < 30:
            continue
        pts = cnt.reshape(-1, 2)
        n = len(pts)
        edge_pts += n
        ys = np.clip(pts[:, 1], 0, h - 1)
        xs = np.clip(pts[:, 0], 0, w - 1)

        has_outline = near_dark[ys, xs] > 0
        missing_pts += int((~has_outline).sum())

        # Outline thickness on outlined edge pixels
        outlined_idx = np.where(has_outline)[0]
        if len(outlined_idx) > 10:
            t_vals = dist_to_interior[ys[outlined_idx], xs[outlined_idx]]
            # Cap extreme values (solid dark areas like hair shadows)
            t_vals = t_vals[(t_vals >= 1.0) & (t_vals <= 12.0)]
            if len(t_vals) > 10:
                thickness_vals.extend(t_vals.tolist())

        # High-frequency jaggedness: deviation from 9-pt moving average along closed contour
        if n >= 15:
            pts_f = pts.astype(np.float32)
            # Circular wrap
            pad_k = 4
            wrapped = np.vstack([pts_f[-pad_k:], pts_f, pts_f[:pad_k]])
            kernel = np.ones(2 * pad_k + 1, dtype=np.float32) / (2 * pad_k + 1)
            sx = np.convolve(wrapped[:, 0], kernel, mode="valid")
            sy = np.convolve(wrapped[:, 1], kernel, mode="valid")
            dev = np.sqrt((pts_f[:, 0] - sx) ** 2 + (pts_f[:, 1] - sy) ** 2)
            # Fraction of edge points with sharp wobble (> 0.85 px from local smooth curve)
            jagged_vals.extend((dev > 0.85).astype(np.float32).tolist())

    missing_pct = (missing_pts / edge_pts * 100.0) if edge_pts > 0 else 0.0
    jagged_pct = (float(np.mean(jagged_vals)) * 100.0) if jagged_vals else 0.0
    thick_std = float(np.std(thickness_vals)) if len(thickness_vals) > 10 else 0.0
    thick_med = float(np.median(thickness_vals)) if len(thickness_vals) > 10 else 0.0

    # 4. Protruding nubs (small spikes on boundary)
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    nub_px = int(cv2.subtract(mask, cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)).sum())
    nub_ratio = nub_px / max(edge_pts, 1)

    is_no_outline = name in NO_OUTLINE_PARTS
    if is_no_outline:
        score = len(frag_areas) * 20.0 + len(dust_areas) * 5.0 + jagged_pct * 0.5
    else:
        score = (
            missing_pct * 1.1
            + len(frag_areas) * 20.0
            + len(dust_areas) * 4.0
            + jagged_pct * 1.4
            + max(0.0, thick_std - 1.2) * 8.0
            + min(nub_ratio * 25.0, 15.0)
        )

    return {
        "name": name, "w": w, "h": h, "area": total_px,
        "missing_pct": round(missing_pct, 1),
        "jagged_pct": round(jagged_pct, 1),
        "thick_med": round(thick_med, 1),
        "thick_std": round(thick_std, 2),
        "frag_cnt": len(frag_areas), "frag_px": sum(frag_areas),
        "dust_cnt": len(dust_areas),
        "nub_ratio": round(nub_ratio, 2),
        "score": round(score, 1),
        "is_no_outline": is_no_outline,
    }

def make_checkerboard(w, h, tile=10):
    y, x = np.indices((h, w))
    board = (((x // tile) + (y // tile)) % 2)
    c1 = np.array([235, 235, 235], dtype=np.uint8)
    c2 = np.array([205, 205, 205], dtype=np.uint8)
    rgb = np.where(board[:, :, None] == 0, c1, c2)
    return Image.fromarray(rgb, mode="RGB")

def build_contact_sheets(results, sprites_dir, out_dir):
    cols, rows = 5, 4
    per_sheet = cols * rows
    cell_w, cell_h = 260, 280
    pad = 12
    header_h = 46

    num_sheets = math.ceil(len(results) / per_sheet)
    for s_idx in range(num_sheets):
        chunk = results[s_idx * per_sheet : (s_idx + 1) * per_sheet]
        sheet_w = cols * cell_w + (cols + 1) * pad
        sheet_h = rows * cell_h + (rows + 1) * pad
        canvas = Image.new("RGB", (sheet_w, sheet_h), (38, 40, 48))
        draw = ImageDraw.Draw(canvas)

        for idx, item in enumerate(chunk):
            r_i = idx // cols
            c_i = idx % cols
            x0 = pad + c_i * (cell_w + pad)
            y0 = pad + r_i * (cell_h + pad)

            if item["is_no_outline"]:
                bar_col = (70, 95, 130)
            elif item["score"] >= 28:
                bar_col = (180, 50, 50)
            elif item["score"] >= 15:
                bar_col = (185, 125, 35)
            else:
                bar_col = (55, 125, 75)

            draw.rectangle([x0, y0, x0 + cell_w, y0 + header_h], fill=bar_col)
            title = f"{item['name']} ({item['w']}x{item['h']})"
            sub = f"S:{item['score']} | M:{item['missing_pct']}% | J:{item['jagged_pct']}% | F:{item['frag_cnt']}/{item['dust_cnt']}"
            draw.text((x0 + 6, y0 + 6), title, fill=(255, 255, 255))
            draw.text((x0 + 6, y0 + 24), sub, fill=(235, 235, 235))

            body_h = cell_h - header_h
            bg = make_checkerboard(cell_w, body_h, tile=10)
            sp = Image.open(os.path.join(sprites_dir, item["name"])).convert("RGBA")
            scale = min((cell_w - 16) / max(sp.width, 1), (body_h - 16) / max(sp.height, 1), 2.5)
            nw, nh = max(1, int(sp.width * scale)), max(1, int(sp.height * scale))
            sp_resized = sp.resize((nw, nh), Image.Resampling.LANCZOS)
            px = (cell_w - nw) // 2
            py = (body_h - nh) // 2
            bg.paste(sp_resized, (px, py), sp_resized)
            canvas.paste(bg, (x0, y0 + header_h))

        out_path = os.path.join(out_dir, f"audit_sheet_{s_idx + 1}.png")
        canvas.save(out_path)

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("png", help="folder with the part PNGs")
    ap.add_argument("--out", required=True, help="folder for the report and contact sheets")
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.png, "*.png")))
    if not files:
        raise SystemExit("STOP: no PNGs in " + a.png)
    os.makedirs(a.out, exist_ok=True)
    results = [analyze_sprite(f) for f in files]
    results.sort(key=lambda x: (x["is_no_outline"], -x["score"], x["name"]))

    lines = []
    header = f"{'NAME':<18} {'SIZE':<9} {'SCORE':>5} {'MISS%':>6} {'JAG%':>5} {'T_MED':>5} {'T_STD':>5} {'FRAG':>4} {'DUST':>4} {'NUB':>5} {'NOTE'}"
    lines.append(header)
    lines.append("-" * 92)
    for r in results:
        note = "NO_OUTLINE" if r["is_no_outline"] else ""
        lines.append(
            f"{r['name']:<18} {r['w']}x{r['h']:<4} {r['score']:>5.1f} {r['missing_pct']:>6.1f} "
            f"{r['jagged_pct']:>5.1f} {r['thick_med']:>5.1f} {r['thick_std']:>5.2f} "
            f"{r['frag_cnt']:>4d} {r['dust_cnt']:>4d} {r['nub_ratio']:>5.2f} {note}"
        )

    report_text = "\n".join(lines)
    with open(os.path.join(a.out, "audit_report.txt"), "w", encoding="utf-8") as f:
        f.write(report_text)

    build_contact_sheets(results, a.png, a.out)
    print(report_text)

if __name__ == "__main__":
    main()

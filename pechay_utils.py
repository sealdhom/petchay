"""Shared preprocessing, mask and damage-detection helpers for the pechay inpainting project."""
import cv2
import numpy as np
from PIL import Image


def pad_to_square(img, fill=None):
    """Pad a PIL image to a square. RGB uses the median border colour; L (masks) uses 0.
    Returns (square_image, (x_offset, y_offset))."""
    w, h = img.size
    s = max(w, h)
    if img.mode == 'L':
        color = 0 if fill is None else fill
    else:
        img = img.convert('RGB')
        if fill is None:
            a = np.asarray(img)
            border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]], axis=0)
            color = tuple(int(c) for c in np.median(border, axis=0))
        else:
            color = fill
    canvas = Image.new(img.mode, (s, s), color)
    off = ((s - w) // 2, (s - h) // 2)
    canvas.paste(img, off)
    return canvas, off


def leaf_map(rgb):
    """Rough leaf segmentation of an RGB uint8 array -> uint8 {0,1} map."""
    hsv = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    m = ((s >= 40) & (h >= 18) & (h <= 95) & (v >= 40)).astype(np.uint8)
    k = max(3, rgb.shape[0] // 128) | 1
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3 * k, 3 * k), np.uint8))
    return m


def object_region(rgb, leaf=None):
    """The leaf plus its stem and anything lying on it: all non-background pixels connected to the
    leaf, with interior holes filled. The background is the light, unsaturated cloth."""
    hsv = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2HSV)
    S, V = hsv[..., 1].astype(np.float32), hsv[..., 2].astype(np.float32)
    h, w = S.shape
    leaf = leaf_map(rgb) if leaf is None else leaf
    b = max(2, h // 32)
    bg_v = float(np.median(np.concatenate([V[:b].ravel(), V[-b:].ravel(), V[:, :b].ravel(), V[:, -b:].ravel()])))
    fg = (~((S < 40) & (V > 0.6 * bg_v))).astype(np.uint8)
    k = max(3, w // 128) | 1
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    region = np.zeros_like(fg)
    for i in range(1, n):
        comp = lab == i
        if stats[i, cv2.CC_STAT_AREA] >= 0.01 * h * w and leaf[comp].mean() > 0.3:
            region[comp] = 1
    contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(region)
    if contours:
        cv2.drawContours(filled, contours, -1, 1, thickness=-1)
    return filled


def _blob(mask, cx, cy, r, rng):
    n = int(rng.integers(6, 12))
    ang = np.sort(rng.uniform(0, 2 * np.pi, n))
    rad = r * rng.uniform(0.6, 1.3, n)
    pts = np.stack([cx + rad * np.cos(ang), cy + rad * np.sin(ang)], 1).round().astype(np.int32)
    cv2.fillPoly(mask, [pts], 1.0)


def _center(rng, h, w, leaf_pts, p_leaf):
    if leaf_pts is not None and rng.random() < p_leaf:
        y, x = leaf_pts[int(rng.integers(len(leaf_pts)))]
        return int(x), int(y)
    return int(rng.integers(0, w)), int(rng.integers(0, h))


MASK_KINDS = ('spots', 'strokes', 'block', 'mixed')


def make_mask(h, w, rng=None, leaf=None, p_leaf=0.85, max_area=0.45):
    """Random damage mask, float32 HxW in {0,1}. Returns (mask, kind).
    spots = dark/disease spots and insect holes, strokes = tears/scratches/thin occluders,
    block = large occluder or missing chunk, mixed = spots + strokes (+ sometimes a block)."""
    rng = rng if rng is not None else np.random.default_rng()
    leaf_pts = None
    if leaf is not None and leaf.sum() > 0.01 * h * w:
        leaf_pts = np.argwhere(leaf > 0)
    for _ in range(10):
        mask = np.zeros((h, w), np.float32)
        kind = str(rng.choice(MASK_KINDS, p=[0.30, 0.30, 0.15, 0.25]))
        if kind in ('spots', 'mixed'):
            for _ in range(int(rng.integers(3, 16))):
                cx, cy = _center(rng, h, w, leaf_pts, p_leaf)
                _blob(mask, cx, cy, rng.uniform(w / 80, w / 16), rng)
        if kind in ('strokes', 'mixed'):
            for _ in range(int(rng.integers(1, 4))):
                x, y = _center(rng, h, w, leaf_pts, p_leaf)
                width = int(rng.integers(max(3, w // 40), max(4, w // 12)))
                for _ in range(int(rng.integers(1, 6))):
                    ang = rng.uniform(0, 2 * np.pi)
                    length = rng.uniform(w / 16, w / 4)
                    nx = int(np.clip(x + length * np.cos(ang), 0, w - 1))
                    ny = int(np.clip(y + length * np.sin(ang), 0, h - 1))
                    cv2.line(mask, (x, y), (nx, ny), 1.0, width)
                    cv2.circle(mask, (nx, ny), max(1, width // 2), 1.0, -1)
                    x, y = nx, ny
        if kind == 'block' or (kind == 'mixed' and rng.random() < 0.3):
            cx, cy = _center(rng, h, w, leaf_pts, p_leaf)
            bw, bh = rng.uniform(w / 8, w / 3), rng.uniform(h / 8, h / 3)
            if rng.random() < 0.5:
                x0, y0 = int(max(0, cx - bw / 2)), int(max(0, cy - bh / 2))
                x1, y1 = int(min(w - 1, cx + bw / 2)), int(min(h - 1, cy + bh / 2))
                cv2.rectangle(mask, (x0, y0), (x1, y1), 1.0, -1)
            else:
                cv2.ellipse(mask, (cx, cy), (int(bw / 2), int(bh / 2)), float(rng.uniform(0, 180)),
                            0, 360, 1.0, -1)
        if 0.01 <= mask.mean() <= max_area:
            return mask, kind
    if mask.sum() == 0:
        _blob(mask, w // 2, h // 2, w / 10, rng)
    return mask, kind


def detect_damage_mask(rgb, dark_factor=0.6, detect_brown=True, detect_holes=False, brown_hue=22,
                       min_area_frac=0.0002, dilate_px=None):
    """Detect damaged areas on a leaf photo (RGB uint8 array) -> float32 {0,1} mask.
    dark spots:  very dark pixels (< 0.35 x the leaf's median brightness), or pixels darker than
                 dark_factor x median that are NOT green (so shadows between leaves are ignored)
    brown spots: rust/brown/red hues (OpenCV hue < brown_hue or > 165) with some saturation
    holes:       background-like (unsaturated, bright) pixels inside the leaf outline (off by default,
                 because the pale stem can look similar)
    Only pixels on the leaf/stem count; blobs touching the photo border are ignored (table edges)."""
    h, w = rgb.shape[:2]
    hsv = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2HSV)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    leaf = leaf_map(rgb)
    if leaf.sum() == 0:
        return np.zeros((h, w), np.float32)
    region = object_region(rgb, leaf)
    med_v = float(np.median(V[leaf > 0]))
    greenish = (H >= 25) & (H <= 95) & (S >= 60)
    dmg = (V < 0.35 * med_v) | ((V < dark_factor * med_v) & ~greenish)
    if detect_brown:
        dmg |= ((H < brown_hue) | (H > 165)) & (S > 60) & (V > 30)
    if detect_holes:
        dmg |= (S < 30) & (V > med_v)
    dmg = (dmg & (region > 0)).astype(np.uint8)
    dmg = cv2.morphologyEx(dmg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(dmg, connectivity=8)
    keep = np.zeros_like(dmg)
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        touches_border = x == 0 or y == 0 or x + bw >= w or y + bh >= h
        if area >= min_area_frac * h * w and not touches_border:
            keep[lab == i] = 1
    d = dilate_px if dilate_px is not None else max(2, w // 128)
    if d > 0:
        keep = cv2.dilate(keep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d + 1, 2 * d + 1)))
    return keep.astype(np.float32)


def simulate_damage(img, n_spots=10, seed=0):
    """Paint brown/black disease-like spots on a healthy leaf (PIL RGB) for demos.
    Returns (damaged PIL image, true damage mask float32)."""
    rng = np.random.default_rng(seed)
    a = np.asarray(img.convert('RGB')).copy()
    h, w = a.shape[:2]
    leaf = leaf_map(a)
    pts = np.argwhere(leaf > 0)
    mask = np.zeros((h, w), np.float32)
    for _ in range(n_spots):
        y, x = pts[int(rng.integers(len(pts)))] if len(pts) else (h // 2, w // 2)
        one = np.zeros((h, w), np.float32)
        _blob(one, int(x), int(y), rng.uniform(w / 60, w / 22), rng)
        col = np.array([rng.uniform(40, 90), rng.uniform(25, 55), rng.uniform(10, 30)])
        a[one > 0] = (0.15 * a[one > 0] + 0.85 * col).astype(np.uint8)
        mask = np.maximum(mask, one)
    return Image.fromarray(a), mask
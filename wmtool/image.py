"""Gemini sparkle removal for still images (PNG / JPEG / WebP).

Only the pixels in and right around the sparkle change; the rest of the image is written back untouched
(PNG is lossless; JPEG is re-saved with the original quantisation tables so quality does not drop).

1. detect  - find the brightest 4-point-star shaped spot in the lower-right area (template match over sizes);
             repeats, because some images carry two sparkles
2. fit     - fit the sparkle's exact shape, softness, opacity and colour against a smooth fill of the background
3. remove  - un-blend the sparkle to recover the real texture underneath; on flat backgrounds (where a
             semi-transparent sparkle leaves a ghost) use a smooth fill plus grain copied from a clean patch nearby
"""
from __future__ import annotations

import os

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage, optimize
from scipy.signal import fftconvolve

from .engine import WMError, _boxblur, _Harmonic, _star

IMAGE_EXT = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff")
MIN_SCORE = 0.72


def is_image(path: str) -> bool:
    try:
        with Image.open(path) as im:
            return getattr(im, "n_frames", 1) == 1 and im.format in ("PNG", "JPEG", "WEBP", "BMP", "TIFF", "MPO")
    except Exception:
        return False


def out_ext(path: str) -> str:
    with Image.open(path) as im:
        return {"JPEG": ".jpg", "MPO": ".jpg", "WEBP": ".webp", "BMP": ".bmp", "TIFF": ".tif"}.get(im.format, ".png")


# ----------------------------------------------------------------------------- detection
def _detect_one(Y, exclude, corner=0.2):
    """Gemini puts its sparkle in a fixed spot near the bottom-right corner, so only search a corner box."""
    H, W = Y.shape
    s = max(160, int(min(W, H) * corner))
    x0, y0 = max(0, W - s), max(0, H - s)
    S = Y[y0:, x0:].astype(np.float64)
    best = (0.0, 0, 0, 0)
    m = min(W, H)
    for R in np.unique(np.geomspace(m / 130, m / 14, 16).astype(int)):
        R = int(R)
        if R < 4 or 2 * R + 1 >= min(S.shape):
            continue
        T = _star(R).astype(np.float32)
        inside = T > 0
        T -= T.mean()
        T /= np.linalg.norm(T)
        num = fftconvolve(S, T[::-1, ::-1], mode="same")
        k = 2 * R + 1
        m1, m2 = _boxblur(S, R), _boxblur(S * S, R)
        var = np.maximum(m2 - m1 * m1, 0)
        ncc = num / np.sqrt(np.maximum(var, 4.0) * k * k)  # floor: no "matches" on pure flat noise
        ncc[:R], ncc[-R:], ncc[:, :R], ncc[:, -R:] = 0, 0, 0, 0
        ex = exclude[y0:, x0:]
        ncc[ex] = 0
        yy, xx = np.unravel_index(np.argmax(ncc), ncc.shape)
        sc = float(ncc[yy, xx])
        if sc > best[0]:
            # contrast check: inside star brighter than its ring
            win = S[yy - R:yy + R + 1, xx - R:xx + R + 1]
            if win.shape == inside.shape:
                ring = ~ndimage.binary_dilation(inside, iterations=max(1, R // 8))
                c = float(win[inside].mean() - win[ring].mean())
                if c > 3:
                    best = (sc, R, xx + x0, yy + y0)
    return best


def detect(rgb: np.ndarray, max_marks=3):
    Y = rgb[..., :3] @ np.array([0.2126, 0.7152, 0.0722])
    Y = Y.astype(np.float64)
    exclude = np.zeros(Y.shape, bool)
    found = []
    for _ in range(max_marks):
        sc, R, cx, cy = _detect_one(Y, exclude)
        if sc < MIN_SCORE:
            break
        found.append((cx, cy, R, sc))
        exclude[max(0, cy - 2 * R):cy + 2 * R, max(0, cx - 2 * R):cx + 2 * R] = True
    return found


# ----------------------------------------------------------------------------- removal
def _field(xx, yy, cx, cy, R, p):
    return ((np.abs(xx - cx) / R) ** p + (np.abs(yy - cy) / R) ** p) ** (1 / p)


def _remove_one(A, cx, cy, R, log):
    Hh, Ww = A.shape[:2]
    h = int(R * 1.8) + 10
    x0, y0 = max(0, cx - h), max(0, cy - h)
    x1, y1 = min(Ww, cx + h), min(Hh, cy + h)
    C = A[y0:y1, x0:x1].astype(np.float64)
    yy, xx = np.mgrid[0:C.shape[0], 0:C.shape[1]].astype(float)
    lcx, lcy = cx - x0, cy - y0
    # background estimate: harmonic fill of a generous star region
    big = _field(xx, yy, lcx, lcy, R, 0.7) <= 1.3
    hm = _Harmonic(big)
    B = np.stack([hm.fill(C[..., c]) for c in range(3)], -1)
    fitzone = _field(xx, yy, lcx, lcy, R, 0.7) <= 1.45

    def alpha(p):
        cx_, cy_, R_, pp, a0, soft = p[:6]
        f = _field(xx, yy, cx_, cy_, R_, pp)
        return a0 * np.clip((1 - f) * R_ / soft + 0.5, 0, 1)

    # Gemini's sparkle is pure white at partial opacity (a grey-looking sparkle is white over a dark
    # background), so the colour is fixed at 255: this keeps opacity and colour from trading off
    L = np.array([255.0, 255.0, 255.0])

    def resid(p):
        a = alpha(p)[..., None]
        return ((a * L + (1 - a) * B - C)[fitzone]).ravel()

    p0 = [lcx, lcy, R * 1.0, 0.62, 0.45, 1.0]
    lo = [lcx - R * 0.3, lcy - R * 0.3, R * 0.6, 0.35, 0.05, 0.3]
    hi = [lcx + R * 0.3, lcy + R * 0.3, R * 1.5, 1.2, 0.85, 4.0]
    r = optimize.least_squares(resid, p0, bounds=(lo, hi), x_scale="jac", max_nfev=300)
    p = r.x
    a = alpha(p)
    log(f"  sparkle at ({x0 + p[0]:.0f},{y0 + p[1]:.0f}) radius {p[2]:.0f}px, opacity {p[4]:.2f}, "
        f"fit error {np.sqrt(np.mean(r.fun ** 2)):.1f}")
    a3 = np.minimum(a, 0.9)[..., None]
    unb = (C - a3 * L) / (1 - a3)
    f = _field(xx, yy, p[0], p[1], p[2], p[3])
    mask = f <= 1.0 + (2.5 + p[5]) / p[2]
    mask = ndimage.binary_dilation(mask, iterations=2)
    # harmonic fill over the exact mask (better than the generous one)
    hm2 = _Harmonic(mask)
    B2 = np.stack([hm2.fill(C[..., c]) for c in range(3)], -1)
    detail = unb - B2
    interior = (a >= p[4] * 0.5)
    offset = float(np.abs(detail[interior].mean(axis=0)).mean()) if interior.any() else 0.0
    if interior.any():
        detail -= detail[interior].mean(axis=0)
    detail = np.sign(detail) * np.maximum(np.abs(detail) - 2.0, 0)
    w = np.clip((ndimage.distance_transform_edt(a >= p[4] * 0.5) - 1.5) / 2.5, 0, 1)[..., None]
    # texture of the surroundings decides: real texture -> keep recovered detail; flat -> fill + grain
    Yc = C.mean(-1)
    ring = ndimage.binary_dilation(mask, iterations=max(4, int(R * 0.4))) & ~mask
    hp = Yc - ndimage.gaussian_filter(Yc, 2.0)
    tex = float(np.std(hp[ring])) if ring.any() else 0
    # Keep the recovered detail only if it does not leave the sparkle's outline behind (fit slightly off);
    # judge the actual result in a band around the outline, against the normal texture of the surroundings
    fe = _field(xx, yy, p[0], p[1], p[2], p[3])
    band = (fe > 0.75) & (fe < 1.2)
    noise = 1.4826 * float(np.median(np.abs(hp[ring]))) if ring.any() else 0.5

    def ghost_of(img):
        g = img.mean(-1)
        h_ = g - ndimage.gaussian_filter(g, 2.0)
        return float(np.mean(np.abs(h_[band]))) / max(noise, 0.5)

    ghost = ghost_of(B2 + w * detail)
    ghost0 = ghost_of(B2)
    k = 1.0 if ghost < max(1.5, ghost0 * 1.3) else 0.0
    # near-black, low-texture backgrounds: any small opacity error shows as a faint star, so fill instead
    if float(B2[mask].mean()) < 35 and tex < 4:
        k = 0.0
    log(f"  texture {tex:.1f} noise {noise:.1f}, outline ghost {ghost:.2f} (fill {ghost0:.2f}) -> "
        f"{'recovered texture' if k else 'smooth fill + grain'}")
    out = B2 + w * k * detail
    out_level = (out - B2)[interior].mean(axis=0) if interior.any() else 0
    out = out - out_level  # brightness inside the sparkle follows the surroundings exactly
    if noise > 0.6:
        # borrow grain from the cleanest nearby patch so the filled area isn't unnaturally smooth
        hpc = C - ndimage.gaussian_filter(C, (2, 2, 0))
        grain = None
        for dx, dy in ((-2, 0), (0, -2), (-2, -2), (2, 0), (0, 2), (-3, 0), (0, -3), (-3, -3), (-4, 0), (0, -4), (2, -2), (-2, 2)):
            sx, sy = x0 + dx * h, y0 + dy * h
            if 0 <= sx and 0 <= sy and sx + C.shape[1] <= Ww and sy + C.shape[0] <= Hh:
                D = A[sy:sy + C.shape[0], sx:sx + C.shape[1]].astype(np.float64)
                g = D - ndimage.gaussian_filter(D, (2, 2, 0))
                gm = g.mean(-1)
                mad = 1.4826 * float(np.median(np.abs(gm)))
                edgy = float(np.std(gm)) / max(mad, 0.3)  # >2: contains edges/objects, not just grain
                lowf = ndimage.gaussian_filter(D.mean(-1), 3.0)
                struct = float(np.std(lowf - ndimage.gaussian_filter(lowf, 12.0)))  # strands, edges, objects
                cost = struct + 0.5 * abs(mad - noise) + 2 * max(0.0, edgy - 1.6)
                if grain is None or cost < grain[0]:
                    grain = (cost, g * (noise / max(mad, 0.3) if mad > 0.3 else 0))
        if grain is not None:
            out = out + (1 - w * k) * grain[1]  # grain wherever the smooth fill is used
        del hpc
    soft = ndimage.gaussian_filter(mask.astype(float), 0.8)[..., None]
    soft[~ndimage.binary_dilation(mask, iterations=2)] = 0
    res = soft * out + (1 - soft) * C
    A[y0:y1, x0:x1] = res
    return {"x": round(x0 + p[0]), "y": round(y0 + p[1]), "r": round(p[2]), "opacity": round(float(p[4]), 2),
            "ghost": round(ghost, 2), "offset": round(offset, 2), "noise": round(noise, 2), "tex": round(tex, 2), "fit": round(float(np.sqrt(np.mean(r.fun ** 2))), 2), "mode": "unblend" if k else "fill"}


def process_image(src: str, dst: str, log=print, box=None) -> dict:
    im = Image.open(src)
    fmt = im.format
    icc = im.info.get("icc_profile")
    im = ImageOps.exif_transpose(im) if fmt in ("JPEG", "MPO") else im
    exif = im.info.get("exif")
    mode = im.mode
    alpha_ch = None
    if mode in ("RGBA", "LA"):
        alpha_ch = im.getchannel("A")
    rgb = np.asarray(im.convert("RGB")).astype(np.float64)
    log(f"image: {im.width}x{im.height} {fmt} {mode}")
    if box:
        x, y, w, h = box
        marks = [(x + w // 2, y + h // 2, max(w, h) // 2, 1.0)]
    else:
        marks = detect(rgb)
    if not marks:
        raise WMError("no Gemini sparkle found in the lower-right part of this image")
    A = rgb.copy()
    results = []
    for cx, cy, R, sc in marks:
        log(f"found sparkle (match {sc:.2f})")
        results.append(_remove_one(A, cx, cy, R, log))
    out = np.clip(np.round(A), 0, 255).astype(np.uint8)
    # keep every pixel that did not change bit-identical to the source
    same = np.all(np.abs(A - rgb) < 0.5, axis=-1)
    out[same] = np.asarray(im.convert("RGB"))[same]
    o = Image.fromarray(out, "RGB")
    if alpha_ch is not None:
        o.putalpha(alpha_ch)
    elif mode == "L":
        o = o.convert("L")
    kw = {}
    if icc:
        kw["icc_profile"] = icc
    if exif:
        kw["exif"] = exif
    ext = os.path.splitext(dst)[1].lower()
    if ext in (".jpg", ".jpeg"):
        if fmt in ("JPEG", "MPO"):
            with Image.open(src) as src_im:
                _save_jpeg_keep(o, src_im, dst, kw)
        else:
            o.convert("RGB").save(dst, "JPEG", quality=95, subsampling=0, **kw)
    elif ext == ".webp":
        o.save(dst, "WEBP", lossless=True, **kw)
    else:
        o.save(dst, "PNG", optimize=True, **kw)
    changed = int((~same).sum())
    log(f"done: {dst} ({changed} pixels changed, {os.path.getsize(dst) / 1e6:.2f} MB)")
    return {"marks": results, "pixels_changed": changed, "size_mb": round(os.path.getsize(dst) / 1e6, 2),
            "detection": {"cx": results[0]["x"], "cy": results[0]["y"], "note": f"{len(results)} sparkle(s)"}}


def _save_jpeg_keep(o, src_im, dst, kw):
    """Re-save with the source's own quantisation tables and chroma subsampling: no extra quality loss."""
    from PIL import JpegImagePlugin
    try:
        sub = JpegImagePlugin.get_sampling(src_im)
    except Exception:
        sub = 0
    o.convert("RGB").save(dst, "JPEG", qtables=src_im.quantization, subsampling=sub if sub >= 0 else 0,
                          **kw)

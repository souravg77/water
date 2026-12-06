"""Gemini/Veo sparkle watermark removal engine for The Claudetoons.

Pipeline (no colour conversion anywhere; frames stay in the source's own YUV):
  1. probe     - read size (rotation aware), fps, duration, pix_fmt and colour tags
  2. detect    - sample frames, find the static semi-transparent sparkle (any size/position)
  3. estimate  - learn the sparkle's per-pixel opacity (alpha) and white level from the clip itself
  4. process   - per frame: undo the alpha blend in the middle of the sparkle and fill the soft
                 edge with a smooth (harmonic) fill, then optionally lay the channel badge on top
  5. encode    - 2-pass x265 (default) or x264 at a bitrate that keeps the file under the size cap,
                 same resolution/fps, original audio copied, source colour tags copied.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, asdict

import numpy as np
from scipy import ndimage
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import splu

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_BADGE = os.path.join(HERE, "assets", "badge.png")


DETAIL_CLIP = 60.0
NOISE_FLOOR = 2.5


class WMError(Exception):
    pass


def _run(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, **kw)
    if r.returncode != 0:
        raise WMError(f"{cmd[0]} failed: {r.stderr.decode(errors='replace')[-1500:]}")
    return r.stdout


# ----------------------------------------------------------------------------- probe
@dataclass
class Info:
    path: str
    width: int
    height: int
    fps: str            # exact rational, e.g. "30/1"
    fps_f: float
    duration: float
    nframes: int
    pix_fmt: str        # pix_fmt we decode to (8-bit 4:2:0)
    src_pix_fmt: str
    color_range: str | None
    color_space: str | None
    color_trc: str | None
    color_primaries: str | None
    has_audio: bool
    audio_kbps: float
    video_kbps: float
    codec: str


def probe(path: str) -> Info:
    j = json.loads(_run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", path]))
    vs = [s for s in j["streams"] if s["codec_type"] == "video" and not s.get("disposition", {}).get("attached_pic")]
    if not vs:
        raise WMError("no video stream in file")
    v = vs[0]
    aus = [s for s in j["streams"] if s["codec_type"] == "audio"]
    w, h = int(v["width"]), int(v["height"])
    rot = 0
    for sd in v.get("side_data_list", []) or []:
        if "rotation" in sd:
            rot = int(float(sd["rotation"]))
    if "rotate" in v.get("tags", {}):
        rot = int(v["tags"]["rotate"])
    if abs(rot) % 180 == 90:
        w, h = h, w
    fr = v.get("r_frame_rate")
    def _rate(r):
        try:
            a, b = (int(x) for x in r.split("/"))
            return a / b if b else 0
        except Exception:
            return 0
    if not 1 <= _rate(fr or "0/0") <= 240:  # nonsense r_frame_rate -> use the average
        fr = v.get("avg_frame_rate") or "30/1"
    n, d = (int(x) for x in fr.split("/"))
    fps_f = n / d if d else 30.0
    # snap near-integer rates (phone recordings report e.g. 2999/100)
    if abs(fps_f - round(fps_f)) < 0.1:
        fr, fps_f = f"{round(fps_f)}/1", float(round(fps_f))
    dur = float(v.get("duration") or j["format"].get("duration") or 0)
    nb = int(v.get("nb_frames") or 0) or int(round(dur * fps_f))
    spf = v.get("pix_fmt", "yuv420p")
    full = spf.startswith("yuvj") or v.get("color_range") == "pc"
    pf = "yuvj420p" if spf.startswith("yuvj") else "yuv420p"
    akb = sum(float(a.get("bit_rate") or 128000) for a in aus) / 1000
    vkb = float(v.get("bit_rate") or 0) / 1000
    if not vkb and dur:
        vkb = max(0.0, os.path.getsize(path) * 8 / dur / 1000 - akb)
    return Info(path, w, h, fr, fps_f, dur, nb, pf, spf,
                v.get("color_range") or ("pc" if full else None),
                v.get("color_space"), v.get("color_transfer"), v.get("color_primaries"),
                bool(aus), akb, vkb, v.get("codec_name", "?"))


def _frame_bytes(info: Info) -> int:
    return info.width * info.height * 3 // 2


def _split(buf: bytes, w: int, h: int):
    a = np.frombuffer(buf, np.uint8)
    y = a[: w * h].reshape(h, w)
    u = a[w * h: w * h * 5 // 4].reshape(h // 2, w // 2)
    v = a[w * h * 5 // 4:].reshape(h // 2, w // 2)
    return y, u, v


def _grab(info: Info, t: float, crop=None):
    vf = [] if crop is None else ["-vf", "crop=%d:%d:%d:%d" % crop]
    w, h = (info.width, info.height) if crop is None else crop[:2]
    b = subprocess.run(["ffmpeg", "-v", "error", "-ss", "%.3f" % t, "-i", info.path, "-frames:v", "1", *vf,
                        "-f", "rawvideo", "-pix_fmt", info.pix_fmt, "-"], capture_output=True).stdout
    if len(b) < w * h * 3 // 2:
        return None
    return _split(b[: w * h * 3 // 2], w, h)


def _samples(info: Info, crop, n=40, t0=None, t1=None):
    a = 0.1 if t0 is None else t0
    b = (info.duration - 0.1) if t1 is None else t1
    span = max(b - a, 0.1)
    ts = [a + span * (i + 0.5) / n for i in range(n)]
    with ThreadPoolExecutor(max(2, min(8, os.cpu_count() or 2))) as ex:
        out = [f for f in ex.map(lambda t: _grab(info, t, crop), ts) if f is not None]
    if len(out) < 5:
        raise WMError("could not read enough frames from the video")
    return out


# ----------------------------------------------------------------------------- detect
def _boxblur(a, r):
    k = 2 * r + 1
    c = np.cumsum(np.cumsum(np.pad(a, ((r + 1, r), (r + 1, r)), mode="edge"), 0), 1)
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


@dataclass
class Detection:
    found: bool
    cx: int = 0
    cy: int = 0
    w: int = 0
    h: int = 0
    strength: float = 0.0
    consistency: float = 0.0
    note: str = ""
    rim: int = 0
    # window + masks (window coords are even, for 4:2:0)
    win: tuple = (0, 0, 0, 0)  # x, y, w, h
    mask: np.ndarray | None = field(default=None, repr=False)
    core: np.ndarray | None = field(default=None, repr=False)

    def summary(self):
        d = {k: v for k, v in asdict(self).items() if k not in ("mask", "core")}
        return d


def _star(R, p=0.6):
    """Gemini's 4-point sparkle: |x|^p + |y|^p <= 1 (concave sides)."""
    y, x = np.mgrid[-R:R + 1, -R:R + 1] / R
    return (np.abs(x) ** p + np.abs(y) ** p) <= 1


def detect(info: Info, nsamples=40, region=(0.5, 0.65), t0=None, t1=None) -> tuple[Detection, list]:
    """Find the sparkle: a static, brighter-than-surroundings, 4-point-star shape in the lower-right area.

    1. average the local high-pass ("brighter than neighbours") over frames spread across the clip:
       moving content averages out, the fixed overlay stays
    2. match a star template at many sizes (normalised cross-correlation) and take the best match
    """
    from scipy.signal import fftconvolve
    W, H = info.width, info.height
    x0 = int(W * region[0]) // 2 * 2
    y0 = int(H * region[1]) // 2 * 2
    crop = (W - x0, H - y0, x0, y0)
    frames = _samples(info, crop, nsamples, t0, t1)
    Y = np.stack([f[0] for f in frames]).astype(np.float32)
    r = max(4, W // 60)
    E = np.stack([y - _boxblur(y, r) for y in Y])
    meanE = E.mean(0)
    pos = (E > 1.5).mean(0)
    S = np.clip(meanE, 0, None) * pos
    best = (0.0, 0, 0, 0)
    for R in np.unique(np.geomspace(W / 110, W / 20, 14).astype(int)):
        R = int(R)
        if R < 4:
            continue
        T = _star(R).astype(np.float32)
        T -= T.mean()
        T /= np.linalg.norm(T)
        num = fftconvolve(S, T[::-1, ::-1], mode="same")
        k = 2 * R + 1
        m1, m2 = _boxblur(S, R), _boxblur(S * S, R)
        ncc = num / np.sqrt(np.maximum(m2 - m1 * m1, 1e-6) * k * k)
        ncc[:R], ncc[-R:], ncc[:, :R], ncc[:, -R:] = 0, 0, 0, 0
        yy, xx = np.unravel_index(np.argmax(ncc), ncc.shape)
        if ncc[yy, xx] > best[0]:
            best = (float(ncc[yy, xx]), R, int(xx), int(yy))
    score, R, px, py = best
    if score < 0.5:
        return Detection(False, strength=score, note="no sparkle-shaped overlay found in the lower-right area"), frames
    # precise mask: the bright static blob at the match, limited to a slightly enlarged star
    hull = np.zeros_like(S, bool)
    Rh = int(R * 1.3) + 2
    st = _star(Rh, 0.75)
    ys0, xs0 = py - Rh, px - Rh
    sy0, sx0 = max(0, -ys0), max(0, -xs0)
    sy1 = min(st.shape[0], S.shape[0] - ys0)
    sx1 = min(st.shape[1], S.shape[1] - xs0)
    hull[ys0 + sy0: ys0 + sy1, xs0 + sx0: xs0 + sx1] = st[sy0:sy1, sx0:sx1]
    peak = float(meanE[max(0, py - 2):py + 3, max(0, px - 2):px + 3].max())
    comp = (meanE > max(1.5, 0.2 * peak)) & hull
    lab, _ = ndimage.label(comp)
    l = lab[py, px]
    comp = (lab == l) if l else comp
    tmpl = np.zeros_like(hull)
    st0 = _star(R)
    tmpl[py - R:py + R + 1, px - R:px + R + 1] = st0
    if comp.sum() < 0.4 * tmpl.sum():
        comp = tmpl
    ys, xs = np.nonzero(comp)
    cons = float(pos[comp].mean())
    peak = float(meanE[comp].max())
    det = Detection(True, int(round(xs.mean())) + x0, int(round(ys.mean())) + y0, int(np.ptp(xs)) + 1,
                    int(np.ptp(ys)) + 1, peak, cons, note=f"match {score:.2f}")
    near = ndimage.binary_dilation(hull, iterations=max(3, R // 3))
    negc = (E < -1.0).mean(0)
    _make_masks(det, comp, (x0, y0), np.where(near, meanE, 0), W, H, negc=np.where(near, negc, 0))
    return det, frames


def _make_masks(det: Detection, comp, origin, meanE, W, H, negc=None):
    x0, y0 = origin
    s = max(det.w, det.h)
    pad = max(8, s // 2 + 6)
    wx = max(0, (det.cx - s // 2 - pad)) // 2 * 2
    wy = max(0, (det.cy - s // 2 - pad)) // 2 * 2
    ww = min(W - wx, s + 2 * pad + 2) // 2 * 2
    wh = min(H - wy, s + 2 * pad + 2) // 2 * 2
    det.win = (wx, wy, ww, wh)
    # component + its faint halo (connected, >0.08 of peak), in window coords
    sub = meanE[wy - y0: wy - y0 + wh, wx - x0: wx - x0 + ww]
    c = comp[wy - y0: wy - y0 + wh, wx - x0: wx - x0 + ww]
    halo, _ = ndimage.label(sub > max(1.0, 0.08 * det.strength))
    keep = np.unique(halo[c & (halo > 0)])
    core = c | np.isin(halo, keep[keep > 0])
    core = ndimage.binary_fill_holes(core)
    # Gemini's sparkle also carries a faint dark rim just outside it; it must be filled too,
    # otherwise the fill picks up the dark rim and leaves a grey "ghost" on flat backgrounds
    if negc is not None:
        nc = negc[wy - y0: wy - y0 + wh, wx - x0: wx - x0 + ww]
        # darker than its surroundings in (nearly) every sampled frame = part of the overlay, not the scene
        rim = (nc > 0.85) & (sub < -1.0) & ndimage.binary_dilation(core, iterations=max(3, W // 240))
    else:
        rim = np.zeros_like(core)
    det.rim = int(rim.sum())
    grow = max(2, round(W / 480))
    det.core = core
    det.mask = ndimage.binary_dilation(core | rim, iterations=grow)


def fallback_detection(info: Info) -> Detection:
    """Known Gemini position (scaled from 1080x1920: centre 1005,1845, ~40px) when auto-detect fails."""
    W, H = info.width, info.height
    k = W / 1080
    cx, cy, s = int(1008 * k), int(1845 * H / 1920), int(44 * k)
    det = Detection(True, cx, cy, s, s, note="auto-detect failed, used the usual Gemini spot")
    yy, xx = np.mgrid[0:H, 0:W]
    comp = (np.abs(xx - cx) + np.abs(yy - cy)) <= s // 2  # diamond ~ star hull
    _make_masks(det, comp, (0, 0), comp.astype(np.float32) * 10, W, H)
    det.strength = 0
    return det


# ----------------------------------------------------------------------------- alpha model
@dataclass
class Model:
    win: tuple
    mask: np.ndarray
    alpha: np.ndarray       # luma alpha in window
    L: float                # luma white level of the sparkle
    w_unblend: np.ndarray   # 0..1 weight of the un-blended pixels (rest = smooth fill)
    cmask: np.ndarray
    calpha: np.ndarray
    cw: np.ndarray
    solver_y: object
    solver_c: object
    quality: float
    ring: np.ndarray = None
    core_sel: np.ndarray = None
    ring_sel: np.ndarray = None


class _Harmonic:
    """Laplace fill of masked pixels from their border (factorised once, reused every frame)."""

    def __init__(self, mask: np.ndarray):
        self.mask = mask
        h, w = mask.shape
        idx = -np.ones(mask.shape, np.int64)
        ys, xs = np.nonzero(mask)
        idx[ys, xs] = np.arange(len(ys))
        self.ys, self.xs, self.idx = ys, xs, idx
        A = lil_matrix((len(ys), len(ys)))
        self.nb = []
        for i, (y, x) in enumerate(zip(ys, xs)):
            cnt = 0
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                yy, xx = y + dy, x + dx
                if 0 <= yy < h and 0 <= xx < w:
                    cnt += 1
                    j = idx[yy, xx]
                    if j >= 0:
                        A[i, j] = -1
                    else:
                        self.nb.append((i, yy, xx))
            A[i, i] = cnt
        self.lu = splu(A.tocsc())
        nb = np.array(self.nb) if self.nb else np.zeros((0, 3), int)
        self.nb_i, self.nb_y, self.nb_x = nb[:, 0], nb[:, 1], nb[:, 2]

    def fill(self, img: np.ndarray) -> np.ndarray:
        b = np.zeros(len(self.ys))
        np.add.at(b, self.nb_i, img[self.nb_y, self.nb_x])
        out = img.astype(np.float32).copy()
        out[self.ys, self.xs] = self.lu.solve(b)
        return out


def estimate(info: Info, det: Detection, frames=None, nsamples=40, ranges=None) -> Model:
    wx, wy, ww, wh = det.win
    if ranges:
        tot = sum(b - a for a, b in ranges)
        fr = []
        for a, b in ranges:
            k = max(3, int(round(nsamples * (b - a) / max(tot, 1e-6))))
            try:
                fr += _samples(info, (ww, wh, wx, wy), k, a, b)
            except WMError:
                pass
        if len(fr) < 5:
            fr = _samples(info, (ww, wh, wx, wy), nsamples)
    else:
        fr = _samples(info, (ww, wh, wx, wy), nsamples)
    Y = np.stack([f[0] for f in fr]).astype(np.float32)
    mask, core = det.mask, det.core
    hy = _Harmonic(mask)
    B = np.stack([hy.fill(y) for y in Y])
    D = Y - B
    full = info.pix_fmt == "yuvj420p" or info.color_range == "pc"
    top = 255.0 if full else 235.0
    best = None
    for L in np.arange(top * 0.9, top + 0.5, 1.0):
        den = np.maximum(L - B, 6.0)
        a = np.median(D / den, 0)
        res = np.mean(np.abs(D - a * (L - B))[:, core]) if core.any() else 1e9
        if best is None or res < best[0]:
            best = (res, L, a)
    res, L, a = best
    a = np.clip(a, 0, 0.6)
    a[~mask] = 0
    # how well does a clean un-blend explain the data? (fallback to pure fill if badly)
    spread = float(np.mean(np.abs(D)[:, core])) if core.any() else 0
    quality = float(max(0.0, 1 - res / max(spread, 1e-3)))
    # un-blend only well inside the sparkle; soft edge (where compression smears) gets the smooth fill
    dist = ndimage.distance_transform_edt(core)
    edge = max(1.5, info.width / 540)
    w = np.clip((dist - edge) / edge, 0, 1) * (quality > 0.35)
    w = ndimage.gaussian_filter(w.astype(np.float32), 0.7) * core
    # chroma (half resolution)
    cmask = mask.reshape(wh // 2, 2, ww // 2, 2).any(axis=(1, 3))
    cmask = ndimage.binary_dilation(cmask)
    calpha = a.reshape(wh // 2, 2, ww // 2, 2).mean(axis=(1, 3))
    cw = w.reshape(wh // 2, 2, ww // 2, 2).min(axis=(1, 3))
    ring = ndimage.binary_dilation(mask, iterations=max(3, int(edge * 2))) & ~mask
    core_sel = a > 0.5 * a.max() if a.max() > 0 else core
    return Model(det.win, mask, a.astype(np.float32), float(L), w.astype(np.float32),
                 cmask, calpha.astype(np.float32), cw.astype(np.float32), hy, _Harmonic(cmask), quality, ring,
                 core_sel, mask.copy())


def clean_window(m: Model, y, u, v, scale=1.0):
    """y,u,v: window planes (uint8). scale: sparkle strength in this frame (1 = full, <1 = fading in/out)."""
    yf = y.astype(np.float32)
    fill = m.solver_y.fill(yf)
    al = m.alpha * scale
    unb = (yf - al * m.L) / (1 - al)
    # keep the un-blended texture but take the brightness level from the smooth fill:
    # removes any leftover light/dark "ghost" of the sparkle when the opacity estimate is a bit off
    detail = unb - fill
    sel = m.w_unblend > 0.5
    if sel.any():
        detail -= np.median(detail[sel])
    detail = ndimage.gaussian_filter(np.clip(detail, -DETAIL_CLIP, DETAIL_CLIP), 0.6)
    # soft-threshold: drops the faint compression mottle left by the sparkle's edges, keeps real texture
    detail = np.sign(detail) * np.maximum(np.abs(detail) - NOISE_FLOOR, 0)
    # flat surroundings (sky, wall, plain backdrop): the smooth fill alone is the cleanest answer
    ring = yf[m.ring]
    tex = float(np.std(ring - _boxblur(yf, 2)[m.ring])) if ring.size else 0.0
    k = float(np.clip((tex - 1.0) / 2.5, 0, 1))
    detail *= k
    out_y = np.where(m.mask, fill + m.w_unblend * detail, yf)
    res = [np.clip(out_y + 0.5, 0, 255).astype(np.uint8)]
    for c in (u, v):
        cf = c.astype(np.float32)
        cfill = m.solver_c.fill(cf)
        ca = m.calpha * scale
        cd = (cf - ca * 128.0) / (1 - ca) - cfill
        csel = m.cw > 0.5
        if csel.any():
            cd -= np.median(cd[csel])
        oc = np.where(m.cmask, cfill + k * m.cw * np.sign(cd) * np.maximum(np.abs(np.clip(cd, -DETAIL_CLIP / 2, DETAIL_CLIP / 2)) - NOISE_FLOOR / 2, 0), cf)
        res.append(np.clip(oc + 0.5, 0, 255).astype(np.uint8))
    return res


def presence(m: Model, y):
    """How strongly this sparkle is present in one frame's window: ~1 = fully there, ~0 = not there."""
    yf = y.astype(np.float32)
    fill = m.solver_y.fill(yf)
    sel = m.ring_sel
    pred = (m.alpha * (m.L - fill))[sel]
    d = (yf - fill)[sel]
    den = float(np.dot(pred, pred))
    if den < 1e-6:
        return 0.0, 0.0
    r = float(np.dot(d, pred)) / den
    # shape check: bright content that is not star-shaped (text, highlights) must not count as the sparkle
    cos = float(np.dot(d, pred)) / (np.sqrt(den) * max(float(np.linalg.norm(d)), 1e-6))
    return r, cos


def find_marks(info: Info, log=print, chunk=5.0):
    """Clips joined from several Gemini videos can have the sparkle in different places / sizes, or not at
    all in some parts. Detect per time chunk, then merge chunks that show the same sparkle."""
    n = max(1, int(round(info.duration / chunk)))
    edges = [info.duration * i / n for i in range(n + 1)]
    found = []  # (det, [(t0, t1), ...])
    for i in range(n):
        a, b = edges[i] + (0.05 if i == 0 else 0), edges[i + 1] - (0.05 if i == n - 1 else 0)
        try:
            det, _ = detect(info, nsamples=16, t0=a, t1=b)
        except WMError:
            continue
        if not det.found:
            log(f"  {a:5.1f}-{b:5.1f}s: no sparkle")
            continue
        log(f"  {a:5.1f}-{b:5.1f}s: sparkle at ({det.cx},{det.cy}) size {det.w}x{det.h} {det.note}")
        for j, (d, rs) in enumerate(found):
            # same spot (centres closer than a quarter of the bigger size) = same sparkle, even if one
            # chunk measured it a bit bigger or smaller
            if abs(d.cx - det.cx) <= max(4, max(d.w, det.w) // 4) and abs(d.cy - det.cy) <= max(4, max(d.h, det.h) // 4):
                rs.append((a, b))
                if det.strength > d.strength and det.mask.sum() >= d.mask.sum() * 0.8:
                    found[j] = (det, rs)  # keep the cleaner detection, remember all its time ranges
                break
        else:
            found.append((det, [(a, b)]))
    return found


def frame_presence(info: Info, models, log=print):
    """Per frame and per sparkle model: how much to remove (0 = leave the frame alone, 1 = full)."""
    out = []
    for m in models:
        wx, wy, ww, wh = m.win
        dec = subprocess.Popen(["ffmpeg", "-v", "error", "-i", info.path, "-map", "0:v:0", *_passthrough(),
                                "-vf", f"crop={ww}:{wh}:{wx}:{wy}", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                               stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        r, c = [], []
        while True:
            b = dec.stdout.read(ww * wh)
            if len(b) < ww * wh:
                break
            ri, ci = presence(m, np.frombuffer(b, np.uint8).reshape(wh, ww))
            r.append(ri)
            c.append(ci)
        dec.wait()
        r = np.array(r) if r else np.zeros(1)
        c = np.array(c) if c else np.zeros(1)
        rs = ndimage.median_filter(r, size=9, mode="nearest")
        cs = ndimage.median_filter(c, size=9, mode="nearest")
        strong = (rs > 0.35) & (cs > 0.65)
        # hysteresis: over busy content (text, edges) the shape match drops, so accept weaker frames
        # only when they join a run where the sparkle is clearly there
        weak = (rs > 0.5) & (rs < 2.0) & (cs > 0.4)
        near = ndimage.binary_dilation(strong, iterations=max(1, int(info.fps_f * 1.5)))
        on = ndimage.binary_propagation(strong, mask=weak | strong) | (weak & near)
        # inside one Gemini clip the sparkle never disappears; it only looks absent while it sits over
        # something bright (a white shoe, text). So close gaps up to 2 s between frames where it is clearly
        # there. A real change (joined clips) lasts longer than that.
        gap = max(7, int(info.fps_f * 2))
        on = ndimage.binary_closing(np.pad(on, gap), structure=np.ones(gap))[gap:-gap] | on
        lab, n = ndimage.label(on)
        for i in range(1, n + 1):  # drop flickers shorter than ~1/5 s
            if (lab == i).sum() < max(4, info.fps_f / 5):
                on[lab == i] = False
        if os.environ.get("WMTOOL_DEBUG"):
            np.save(os.environ["WMTOOL_DEBUG"] + f"_{len(out)}.npy", np.stack([r, c, rs, cs, on]))
        scale = on.astype(np.float32)
        out.append(scale)
        log(f"  sparkle at {m.win[:2]}: present in {on.mean() * 100:.0f}% of frames")
    return out


# ----------------------------------------------------------------------------- badge
_MATRIX = {"bt709": (0.2126, 0.0722), "bt470bg": (0.299, 0.114), "smpte170m": (0.299, 0.114),
           "bt2020nc": (0.2627, 0.0593), "bt2020c": (0.2627, 0.0593)}


def badge_planes(info: Info, badge_path: str, width_frac: float, opacity: float, margin_frac: float,
                 anchor=None):
    """RGBA badge -> YUV planes + alpha in the SOURCE's matrix/range (so the overlay never shifts colour)."""
    from PIL import Image
    im = Image.open(badge_path).convert("RGBA")
    bw = max(16, int(round(info.width * width_frac)) // 2 * 2)
    bh = max(16, int(round(im.height * bw / im.width)) // 2 * 2)
    im = im.resize((bw, bh), Image.LANCZOS)
    a = np.asarray(im, np.float32) / 255.0
    rgb, al = a[..., :3], a[..., 3] * opacity
    kr, kb = _MATRIX.get(info.color_space or "bt709", _MATRIX["bt709"])
    kg = 1 - kr - kb
    lin = rgb  # badge is a display-referred sRGB-ish image; same transfer as video, no linearisation
    Yn = kr * lin[..., 0] + kg * lin[..., 1] + kb * lin[..., 2]
    Cb = (lin[..., 2] - Yn) / (2 * (1 - kb))
    Cr = (lin[..., 0] - Yn) / (2 * (1 - kr))
    full = info.pix_fmt == "yuvj420p" or info.color_range == "pc"
    if full:
        Yv, U, V = Yn * 255, Cb * 255 + 128, Cr * 255 + 128
    else:
        Yv, U, V = 16 + Yn * 219, Cb * 224 + 128, Cr * 224 + 128
    def half(p):
        return p.reshape(bh // 2, 2, bw // 2, 2).mean(axis=(1, 3))
    m = int(round(info.width * margin_frac))
    x = (info.width - m - bw) // 2 * 2
    y = (info.height - m - bh) // 2 * 2
    if anchor is not None:
        x, y = anchor
    return dict(x=x, y=y, w=bw, h=bh, Y=Yv.astype(np.float32), U=half(U).astype(np.float32),
                V=half(V).astype(np.float32), A=al.astype(np.float32), AC=half(al).astype(np.float32))


def _blend(plane, x, y, src, alpha):
    h, w = src.shape
    reg = plane[y:y + h, x:x + w].astype(np.float32)
    plane[y:y + h, x:x + w] = np.clip(reg * (1 - alpha) + src * alpha + 0.5, 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------------- render
_PT = None


def _passthrough():
    """Decode every frame as-is (no dup/drop). '-fps_mode' needs ffmpeg 5.1+, older builds use '-vsync'."""
    global _PT
    if _PT is None:
        try:
            v = subprocess.run(["ffmpeg", "-hide_banner", "-h", "full"], capture_output=True, text=True).stdout
            _PT = ["-fps_mode", "passthrough"] if "-fps_mode" in v else ["-vsync", "passthrough"]
        except Exception:
            _PT = ["-vsync", "passthrough"]
    return _PT

@dataclass
class Options:
    remove: bool = True
    logo: bool = False
    badge: str = DEFAULT_BADGE
    logo_opacity: float = 0.20
    logo_width: float = 160 / 1440
    logo_margin: float = 48 / 1440
    codec: str = "auto"        # auto | hevc | h264
    max_mb: float = 29.0       # target cap (MB = 1e6 bytes); 29 leaves headroom under 30
    preset: str = "medium"
    box: tuple | None = None   # manual x,y,w,h of the watermark (skips detection)


def _tags(info: Info):
    t = []
    if info.color_range:
        t += ["-color_range", info.color_range]
    if info.color_space:
        t += ["-colorspace", info.color_space]
    if info.color_trc:
        t += ["-color_trc", info.color_trc]
    if info.color_primaries:
        t += ["-color_primaries", info.color_primaries]
    return t


def _x265_color(info: Info):
    p = []
    if info.color_primaries:
        p.append(f"colorprim={info.color_primaries}")
    if info.color_trc:
        p.append(f"transfer={info.color_trc}")
    if info.color_space:
        p.append(f"colormatrix={info.color_space}")
    p.append("range=" + ("full" if info.pix_fmt == "yuvj420p" or info.color_range == "pc" else "limited"))
    return p


def plan_bitrate(info: Info, opt: Options):
    budget_bits = opt.max_mb * 1e6 * 8 * 0.97  # container overhead
    akbps = info.audio_kbps if info.has_audio else 0
    vk = budget_bits / max(info.duration, 1) / 1000 - akbps
    codec = opt.codec
    if codec == "auto":
        codec = "hevc"
    # never pay for more bits than are useful: ~3x the source rate is already visually lossless
    ceiling = max(info.video_kbps * 3, 4000) if info.video_kbps else 40000
    vk = min(vk, ceiling, 40000)
    if vk < 300:
        raise WMError("clip too long to fit the size cap at a watchable quality; raise max size")
    return codec, int(vk)


def manual_detection(info: Info, box) -> Detection:
    x, y, w, h = box
    det = Detection(True, x + w // 2, y + h // 2, w, h, note="manual box")
    comp = np.zeros((info.height, info.width), bool)
    comp[y:y + h, x:x + w] = True
    _make_masks(det, comp, (0, 0), comp.astype(np.float32) * 10, info.width, info.height)
    det.mask = det.core.copy()
    det.core = ndimage.binary_erosion(det.core, iterations=2)
    return det


def process(src: str, dst: str, opt: Options, log=print, progress=None) -> dict:
    from . import image
    if image.is_image(src):
        if opt.logo:
            log("note: the logo option is only used for videos; images just get the watermark removed")
        res = image.process_image(src, dst, log=log, box=opt.box)
        if progress:
            progress(1.0)
        return res
    return _process_video(src, dst, opt, log, progress)


def _process_video(src: str, dst: str, opt: Options, log=print, progress=None) -> dict:
    info = probe(src)
    if info.width % 2 or info.height % 2:
        raise WMError("odd frame size not supported")
    log(f"source: {info.width}x{info.height} {info.fps_f:g}fps {info.duration:.1f}s {info.src_pix_fmt} "
        f"range={info.color_range} matrix={info.color_space} codec={info.codec}")
    models, dets, pres = [], [], []
    if opt.remove:
        if opt.box:
            dets = [(manual_detection(info, opt.box), None)]
        else:
            log("looking for the watermark through the whole clip:")
            dets = find_marks(info, log)
            if not dets:
                log("WARNING: no sparkle found by auto-detect; trying the usual Gemini position")
                dets = [(fallback_detection(info), None)]
        kept = []
        for det, rs in dets:
            m = estimate(info, det, ranges=rs)
            ok = opt.box or (m.alpha.max() >= 0.15 and m.quality >= 0.4)
            log(f"sparkle ({det.cx},{det.cy}) size {det.w}x{det.h}: white={m.L:.0f} peak alpha={m.alpha.max():.2f} "
                f"fit={m.quality:.2f}" + ("" if ok else "  -> not a real watermark, ignored"))
            if ok:
                models.append(m)
                kept.append((det, rs))
        if not models and not opt.box:
            log("WARNING: no real sparkle confirmed; trying the usual Gemini position")
            det = fallback_detection(info)
            m = estimate(info, det)
            models, kept = [m], [(det, None)]
        dets = kept
        if opt.box:
            pres = [None]
        else:
            log("checking frame by frame where each sparkle is visible:")
            pres = frame_presence(info, models, log)
    det = dets[0][0] if dets else None
    badge = None
    if opt.logo:
        badge = badge_planes(info, opt.badge, opt.logo_width, opt.logo_opacity, opt.logo_margin)
    codec, vk = plan_bitrate(info, opt)
    log(f"encode: {codec} 2-pass {vk} kbps (cap {opt.max_mb} MB)")

    W, H = info.width, info.height
    fb = _frame_bytes(info)
    tmp = tempfile.mkdtemp(prefix="wmtool_")
    try:
        common_in = ["-f", "rawvideo", "-pix_fmt", info.pix_fmt, "-s", f"{W}x{H}", "-framerate", info.fps, "-i", "-"]
        if codec == "hevc":
            xp = ["log-level=error"] + _x265_color(info)
            venc = lambda p: ["-c:v", "libx265", "-preset", opt.preset, "-b:v", f"{vk}k", "-x265-params",
                              ":".join(xp + [f"pass={p}", f"stats={tmp}/x265.log"]), "-tag:v", "hvc1"]
        else:
            venc = lambda p: ["-c:v", "libx264", "-preset", "slow" if opt.preset == "medium" else opt.preset,
                              "-b:v", f"{vk}k", "-pass", str(p), "-passlogfile", f"{tmp}/x264"]
        for p in (1, 2):
            dec = subprocess.Popen(["ffmpeg", "-v", "error", "-i", src, "-map", "0:v:0", *_passthrough(),
                                    "-f", "rawvideo", "-pix_fmt", info.pix_fmt, "-"],
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=tmp)
            if p == 1:
                out = ["-an", "-f", "null", os.devnull]
                extra_in = []
            else:
                extra_in = ["-i", src]
                out = ["-map", "0:v"] + (["-map", "1:a:0", "-c:a", "copy"] if info.has_audio else []) + \
                      ["-movflags", "+faststart", "-shortest", dst]
            enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", *common_in, *extra_in, *venc(p),
                                    "-pix_fmt", info.pix_fmt, *_tags(info), *out],
                                   stdin=subprocess.PIPE, stderr=subprocess.PIPE, cwd=tmp)
            n = 0
            try:
                while True:
                    buf = dec.stdout.read(fb)
                    if len(buf) < fb:
                        break
                    fr = bytearray(buf)
                    y, u, v = (np.frombuffer(fr, np.uint8, W * H).reshape(H, W),
                               np.frombuffer(fr, np.uint8, W * H // 4, W * H).reshape(H // 2, W // 2),
                               np.frombuffer(fr, np.uint8, W * H // 4, W * H * 5 // 4).reshape(H // 2, W // 2))
                    for model, pr in zip(models, pres):
                        sc = 1.0 if pr is None else float(pr[min(n, len(pr) - 1)])
                        if sc <= 0:
                            continue
                        wx, wy, ww, wh = model.win
                        cy_, cu_, cv_ = clean_window(model, y[wy:wy + wh, wx:wx + ww],
                                                     u[wy // 2:(wy + wh) // 2, wx // 2:(wx + ww) // 2],
                                                     v[wy // 2:(wy + wh) // 2, wx // 2:(wx + ww) // 2], sc)
                        y[wy:wy + wh, wx:wx + ww] = cy_
                        u[wy // 2:(wy + wh) // 2, wx // 2:(wx + ww) // 2] = cu_
                        v[wy // 2:(wy + wh) // 2, wx // 2:(wx + ww) // 2] = cv_
                    if badge is not None:
                        b = badge
                        _blend(y, b["x"], b["y"], b["Y"], b["A"])
                        _blend(u, b["x"] // 2, b["y"] // 2, b["U"], b["AC"])
                        _blend(v, b["x"] // 2, b["y"] // 2, b["V"], b["AC"])
                    enc.stdin.write(fr)
                    n += 1
                    if progress and n % 15 == 0:
                        progress(((p - 1) + min(1.0, n / max(info.nframes, 1))) / 2)
            finally:
                try:
                    enc.stdin.close()
                except BrokenPipeError:
                    pass
                dec.stdout.close()
            er = enc.wait()
            dec.wait()
            if er != 0:
                raise WMError("encoder failed: " + enc.stderr.read().decode(errors="replace")[-1500:])
        if progress:
            progress(1.0)
        size = os.path.getsize(dst)
        log(f"done: {dst} {size / 1e6:.1f} MB, {n} frames")
        return {"size_mb": round(size / 1e6, 2), "frames": n, "codec": codec, "kbps": vk,
                "detection": det.summary() if det else None, "marks": len(models), "info": asdict(info)}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

"""Command line:  wmtool clean IN.mp4 [OUT.mp4] [--logo] ...   |   wmtool detect IN.mp4   |   wmtool watch INBOX OUTBOX"""
import argparse
import json
import os
import sys
import time

from . import engine


def _opts(a):
    box = tuple(int(v) for v in a.box.split(",")) if a.box else None
    return engine.Options(remove=not a.no_remove, logo=a.logo, badge=a.badge or engine.DEFAULT_BADGE,
                          logo_opacity=a.opacity / 100, codec=a.codec, max_mb=a.max_mb, preset=a.preset, box=box)


def _out_for(src, outdir=None):
    from . import image
    if image.is_image(src):
        base = os.path.splitext(os.path.basename(src))[0] + "-no-watermark" + image.out_ext(src)
    else:
        base = os.path.splitext(os.path.basename(src))[0] + "-claudetoons.mp4"
    return os.path.join(outdir or os.path.dirname(os.path.abspath(src)), base)


def main(argv=None):
    p = argparse.ArgumentParser(prog="wmtool", description="Remove the Gemini sparkle watermark from a video or image.")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--logo", action="store_true", help="also add The Claudetoons badge (bottom-right)")
        sp.add_argument("--opacity", type=float, default=20, help="badge opacity in %% (default 20)")
        sp.add_argument("--badge", help="badge PNG with transparency (default: bundled Claudetoons badge)")
        sp.add_argument("--codec", choices=["auto", "hevc", "h264"], default="auto")
        sp.add_argument("--max-mb", type=float, default=29.0, help="size cap in MB (default 29, stays under 30)")
        sp.add_argument("--preset", default="medium", help="encoder preset (medium default; slow = better, slower)")
        sp.add_argument("--box", help="manual watermark box x,y,w,h if auto-detect misses")
        sp.add_argument("--no-remove", action="store_true", help="skip watermark removal (logo only)")

    c = sub.add_parser("clean", help="clean one clip")
    c.add_argument("src")
    c.add_argument("dst", nargs="?")
    common(c)
    d = sub.add_parser("detect", help="only report where the watermark is")
    d.add_argument("src")
    w = sub.add_parser("watch", help="keep cleaning every new clip dropped in a folder")
    w.add_argument("inbox")
    w.add_argument("outbox")
    common(w)
    a = p.parse_args(argv)

    try:
        if a.cmd == "detect":
            from . import image
            if image.is_image(a.src):
                import numpy as np
                from PIL import Image
                marks = image.detect(np.asarray(Image.open(a.src).convert("RGB")).astype(float))
                print(json.dumps([{"cx": int(x), "cy": int(y), "r": int(r), "match": round(float(sc), 2)}
                                  for x, y, r, sc in marks], indent=2))
                return 0 if marks else 2
            info = engine.probe(a.src)
            det, _ = engine.detect(info)
            print(json.dumps(det.summary(), indent=2))
            return 0 if det.found else 2
        if a.cmd == "clean":
            dst = a.dst or _out_for(a.src)
            engine.process(a.src, dst, _opts(a),
                           progress=lambda f: print(f"\r{f * 100:5.1f}%", end="", file=sys.stderr, flush=True))
            print(file=sys.stderr)
            return 0
        if a.cmd == "watch":
            os.makedirs(a.outbox, exist_ok=True)
            done_dir = os.path.join(a.inbox, "processed")
            os.makedirs(done_dir, exist_ok=True)
            print(f"watching {a.inbox} ...")
            while True:
                for n in sorted(os.listdir(a.inbox)):
                    f = os.path.join(a.inbox, n)
                    if not os.path.isfile(f) or not n.lower().endswith((".mp4", ".mov", ".m4v", ".mkv", ".webm", ".png", ".jpg", ".jpeg", ".webp")):
                        continue
                    s1 = os.path.getsize(f)
                    time.sleep(2)
                    if os.path.getsize(f) != s1:
                        continue  # still copying
                    try:
                        engine.process(f, _out_for(f, a.outbox), _opts(a))
                        os.replace(f, os.path.join(done_dir, n))
                    except Exception as e:  # keep watching
                        print(f"FAILED {n}: {e}")
                        os.replace(f, os.path.join(done_dir, n + ".failed"))
                time.sleep(5)
    except engine.WMError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

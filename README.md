# Claudetoons Watermark Remover

A self-hosted tool for your Ubuntu server. You upload a Gemini clip **or image**, it finds the sparkle watermark
automatically, removes it, and gives you back a clean MP4 (or the image in its own format). It can also add The Claudetoons logo badge (20% opacity, bottom-right),
which is the same "logo-only finish" we've been doing by hand.

You can use it two ways:

- **Web page over HTTPS.** Log in with a password, then upload from your phone or PC, watch the progress, preview and download.
- **Command line.** Run `wmtool clean clip.mp4`, or use `wmtool watch` to clean every clip dropped into a folder.

## What it does to a clip

1. **Finds the watermark.** It looks at 40 frames spread across the clip, keeps only what stays fixed and brighter than
   its surroundings, and matches a 4-point star shape at many sizes. It works for the small sparkle (1080p/1440p),
   the big 720p one, rotated phone recordings and still scenes. If it ever can't find it, it falls back to the usual
   Gemini spot, and you can pass `--box x,y,w,h` by hand.
   It checks the clip in 5-second pieces, so a video joined from several Gemini clips works even when the
   sparkle changes size or position. Then it checks frame by frame and only touches frames where the sparkle
   is really there, so parts without a sparkle are left alone.
2. **Removes it cleanly.** It learns the sparkle's exact transparency from the clip itself, undoes it in the
   middle of the star so the real picture underneath comes back, and smoothly fills the soft edge and the faint
   dark rim. On flat backgrounds like sky or walls it uses the smooth fill only, so no ghost is left behind.
3. **Keeps your quality rules.**
   - Same resolution and frame rate as the source, never downscaled.
   - Colors match the source exactly. Frames never leave the source's own YUV, and the source's color range,
     matrix, transfer and primaries tags are copied over (tested: mean color drift under 0.05 levels).
   - Under 30 MB with 2-pass HEVC by default (the `hvc1` tag plays on phones, YouTube and Facebook). It uses
     only as many bits as help, so short clips don't come out bloated.
   - Original audio is copied untouched.

## Images

PNG, JPEG and WebP images work too, from the same upload box or `wmtool clean picture.png`. The tool finds the
sparkle near the bottom-right corner, including images that carry two sparkles, and fits its exact shape and
opacity. Where there is real texture underneath, like sand, a road or hair, it recovers that texture. On flat or
very dark backgrounds it fills the spot smoothly and adds matching grain. The output keeps the same size and format.
In a PNG, only the pixels around the sparkle change. A JPEG is re-saved with its original quality settings. The
logo option only applies to videos.

## Install (Ubuntu 22.04 or 24.04)

Copy this folder to the server, then:

```bash
cd watermark-tool
sudo ./install.sh --domain wm.yourdomain.com      # recommended: real HTTPS certificate
# or, with no domain (HTTPS on the server IP, and the browser warns once about the certificate):
sudo ./install.sh
```

It asks you to choose a login password (8+ characters, no spaces or quotes), then installs ffmpeg, Python and
[Caddy](https://caddyserver.com) (which handles HTTPS and renews the certificate automatically). After that it
starts everything as system services and prints the address to open.

**Before you run it with a domain:**

- Point the domain's DNS **A record** to your server's public IP. A free subdomain from duckdns.org works too.
- Open ports **80** and **443** in your cloud provider's firewall or security group. The installer opens them in
  `ufw` if ufw is on.

Re-running `install.sh` upgrades the app and keeps your password and jobs.

## Use it

**Web.** Open the address, log in, and tap the upload box. Tick "Add The Claudetoons logo" if you want the badge.
Clips are processed one at a time. Finished clips are kept for 7 days, then deleted automatically.

**Command line** (on the server):

```bash
wmtool clean clip.mp4                       # -> clip-claudetoons.mp4 next to it
wmtool clean picture.png                    # -> picture-no-watermark.png
wmtool clean clip.mp4 out.mp4 --logo        # also add the 20% logo badge
wmtool clean clip.mp4 --logo --opacity 35   # stronger logo
wmtool clean clip.mp4 --codec h264          # H.264 instead of HEVC
wmtool clean clip.mp4 --max-mb 20           # different size cap
wmtool clean clip.mp4 --box 1320,2440,40,40 # manual watermark box if auto-detect misses
wmtool detect clip.mp4                      # only report where the watermark is
wmtool watch ~/inbox ~/outbox --logo        # keep cleaning every clip dropped in ~/inbox
```

## Speed

This was measured on a 4-core machine. A 10 s 720p clip takes about 25 s, a 30 s 1080p clip about 2.5 min, and a
30 s 1440p clip about 4 min (most of that is the 2-pass HEVC encode). A faster CPU or more cores speeds it up.
You can use `--codec h264` for faster encodes.

## Maintenance

| What | Command |
|---|---|
| App status / logs | `systemctl status wmtool` · `journalctl -u wmtool -f` |
| HTTPS status / logs | `systemctl status caddy` · `journalctl -u caddy -f` |
| Change password | `sudo ./install.sh --password NEWPASSWORD` |
| Settings | `/etc/wmtool/wmtool.env` (then `sudo systemctl restart wmtool`) |
| Jobs and results | `/var/lib/wmtool/jobs/` |
| Use your own badge | replace `/opt/wmtool/wmtool/assets/badge.png` (PNG with transparency) |

## Files

- `wmtool/engine.py` handles detection, removal, the logo and encoding for videos
- `wmtool/image.py` handles detection and removal for still images
- `wmtool/web.py` is the web app (Flask + waitress, password login, job queue)
- `wmtool/cli.py` is the command line
- `install.sh` is the one-step installer (systemd service + Caddy HTTPS)

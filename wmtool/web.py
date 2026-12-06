"""Small password-protected web app: upload clips, they are cleaned one by one, download the results.

Runs on 127.0.0.1:8090 behind Caddy (which provides HTTPS). Settings come from environment variables:
  WMTOOL_PASSWORD   login password (required)
  WMTOOL_SECRET     random string for signing the login cookie (required)
  WMTOOL_DATA       where uploads/results live (default /var/lib/wmtool)
  WMTOOL_KEEP_DAYS  delete finished jobs after this many days (default 7)
"""
import hmac
import json
import os
import queue
import re
import shutil
import threading
import time
import traceback
import uuid

from flask import Flask, Response, abort, jsonify, redirect, request, send_file, session

from . import engine

DATA = os.environ.get("WMTOOL_DATA", "/var/lib/wmtool")
JOBS = os.path.join(DATA, "jobs")
KEEP_DAYS = float(os.environ.get("WMTOOL_KEEP_DAYS", "7"))
PASSWORD = os.environ.get("WMTOOL_PASSWORD", "")
os.makedirs(JOBS, exist_ok=True)

app = Flask(__name__)
app.secret_key = os.environ.get("WMTOOL_SECRET") or os.urandom(32)
app.config.update(MAX_CONTENT_LENGTH=4 * 1024 ** 3, SESSION_COOKIE_SECURE=True, SESSION_COOKIE_HTTPONLY=True,
                  SESSION_COOKIE_SAMESITE="Strict", PERMANENT_SESSION_LIFETIME=30 * 24 * 3600)

work_q: "queue.Queue[str]" = queue.Queue()
lock = threading.Lock()
_fails: dict = {}


# ----------------------------------------------------------------------------- jobs
def _jdir(jid):
    if not re.fullmatch(r"[0-9a-f]{32}", jid or ""):
        abort(404)
    return os.path.join(JOBS, jid)


def _load(jid):
    try:
        with open(os.path.join(_jdir(jid), "job.json")) as f:
            return json.load(f)
    except FileNotFoundError:
        return None


def _save(job):
    d = _jdir(job["id"])
    tmp = os.path.join(d, "job.json.tmp")
    with open(tmp, "w") as f:
        json.dump(job, f)
    os.replace(tmp, os.path.join(d, "job.json"))


def _update(jid, **kw):
    with lock:
        j = _load(jid)
        if j:
            j.update(kw)
            _save(j)
        return j


def worker():
    while True:
        jid = work_q.get()
        j = _load(jid)
        if not j or j["state"] != "queued":
            continue
        d = _jdir(jid)
        _update(jid, state="running", started=time.time(), progress=0)
        logf = open(os.path.join(d, "log.txt"), "a")

        def log(msg):
            logf.write(msg + "\n")
            logf.flush()

        last = [0.0]

        def prog(f):
            if time.time() - last[0] > 1 or f >= 1:
                last[0] = time.time()
                _update(jid, progress=round(f, 3))

        try:
            opt = engine.Options(remove=j["remove"], logo=j["logo"], logo_opacity=j["opacity"] / 100,
                                 max_mb=j["max_mb"], codec=j.get("codec", "auto"))
            from . import image as _img
            src = os.path.join(d, "input")
            out_name = "output" + (_img.out_ext(src) if _img.is_image(src) else ".mp4")
            _update(jid, out=out_name, kind="image" if out_name != "output.mp4" else "video")
            res = engine.process(src, os.path.join(d, out_name), opt, log=log,
                                 progress=prog)
            det = res.get("detection") or {}
            _update(jid, state="done", progress=1, finished=time.time(), size_mb=res["size_mb"],
                    where=(f"{det.get('cx')},{det.get('cy')}" if det else None), note=det.get("note", ""))
            try:
                os.remove(os.path.join(d, "input"))
            except OSError:
                pass
        except Exception as e:
            log(traceback.format_exc())
            _update(jid, state="failed", error=str(e)[:500], finished=time.time())
        finally:
            logf.close()


def janitor():
    while True:
        cutoff = time.time() - KEEP_DAYS * 86400
        for jid in os.listdir(JOBS):
            j = _load(jid) if re.fullmatch(r"[0-9a-f]{32}", jid) else None
            if j and j["state"] in ("done", "failed") and j.get("finished", 0) < cutoff:
                shutil.rmtree(os.path.join(JOBS, jid), ignore_errors=True)
        time.sleep(3600)


def start_background():
    # requeue anything interrupted by a restart
    for jid in sorted(os.listdir(JOBS), key=lambda n: os.path.getmtime(os.path.join(JOBS, n))):
        j = _load(jid) if re.fullmatch(r"[0-9a-f]{32}", jid) else None
        if j and j["state"] in ("queued", "running"):
            if os.path.exists(os.path.join(JOBS, jid, "input")):
                _update(jid, state="queued", progress=0)
                work_q.put(jid)
            else:
                _update(jid, state="failed", error="interrupted")
    threading.Thread(target=worker, daemon=True).start()
    threading.Thread(target=janitor, daemon=True).start()


# ----------------------------------------------------------------------------- auth
@app.before_request
def guard():
    if request.endpoint in ("login", "static", "health"):
        return
    if not session.get("ok"):
        if request.path.startswith("/api/"):
            return jsonify(error="login required"), 401
        return redirect("/login")
    if request.method == "POST" and request.headers.get("X-Requested-With") != "wmtool":
        abort(403)  # CSRF guard: only our own page's JS sends this header


@app.route("/login", methods=["GET", "POST"])
def login():
    err = ""
    if request.method == "POST":
        ip = request.headers.get("X-Forwarded-For", request.remote_addr or "?").split(",")[0].strip()
        n, t = _fails.get(ip, (0, 0))
        if n >= 5 and time.time() - t < 600:
            err = "Too many tries. Wait 10 minutes."
        elif PASSWORD and hmac.compare_digest(request.form.get("password", ""), PASSWORD):
            _fails.pop(ip, None)
            session.permanent = True
            session["ok"] = True
            return redirect("/")
        else:
            _fails[ip] = (n + 1, time.time())
            err = "Wrong password."
    return Response(LOGIN_HTML.replace("{{err}}", err), mimetype="text/html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect("/login")


@app.route("/health")
def health():
    return "ok"


# ----------------------------------------------------------------------------- api
@app.route("/")
def index():
    return Response(INDEX_HTML, mimetype="text/html")


@app.route("/api/upload", methods=["POST"])
def upload():
    f = request.files.get("file")
    if not f or not f.filename:
        return jsonify(error="no file"), 400
    jid = uuid.uuid4().hex
    d = os.path.join(JOBS, jid)
    os.makedirs(d)
    f.save(os.path.join(d, "input"))
    name = re.sub(r"[^\w.\- ]", "_", os.path.basename(f.filename))[:120] or "file"
    try:
        opacity = min(100.0, max(1.0, float(request.form.get("opacity", 20))))
        max_mb = min(2000.0, max(5.0, float(request.form.get("max_mb", 29))))
    except ValueError:
        return jsonify(error="bad number"), 400
    job = dict(id=jid, name=name, created=time.time(), state="queued", progress=0,
               remove=request.form.get("remove", "1") == "1", logo=request.form.get("logo") == "1",
               opacity=opacity, max_mb=max_mb, codec=request.form.get("codec", "auto"))
    if job["codec"] not in ("auto", "hevc", "h264"):
        job["codec"] = "auto"
    with lock:
        _save(job)
    work_q.put(jid)
    return jsonify(job)


@app.route("/api/jobs")
def jobs():
    out = []
    for jid in os.listdir(JOBS):
        if re.fullmatch(r"[0-9a-f]{32}", jid):
            j = _load(jid)
            if j:
                out.append(j)
    out.sort(key=lambda j: j["created"], reverse=True)
    return jsonify(out)


@app.route("/api/jobs/<jid>/download")
def download(jid):
    j = _load(jid)
    out = (j or {}).get("out", "output.mp4")
    if out not in ("output.mp4", "output.png", "output.jpg", "output.webp", "output.bmp", "output.tif"):
        abort(404)
    p = os.path.join(_jdir(jid), out)
    if not j or j["state"] != "done" or not os.path.exists(p):
        abort(404)
    ext = os.path.splitext(out)[1]
    base = os.path.splitext(j["name"])[0] + ("-claudetoons" if ext == ".mp4" else "-no-watermark") + ext
    mt = {".mp4": "video/mp4", ".png": "image/png", ".jpg": "image/jpeg", ".webp": "image/webp",
          ".bmp": "image/bmp", ".tif": "image/tiff"}[ext]
    return send_file(p, as_attachment=request.args.get("view") != "1", download_name=base, mimetype=mt,
                     conditional=True)


@app.route("/api/jobs/<jid>/log")
def joblog(jid):
    p = os.path.join(_jdir(jid), "log.txt")
    return Response(open(p).read() if os.path.exists(p) else "", mimetype="text/plain")


@app.route("/api/jobs/<jid>/delete", methods=["POST"])
def delete(jid):
    j = _load(jid)
    if j and j["state"] == "running":
        return jsonify(error="still running"), 409
    shutil.rmtree(_jdir(jid), ignore_errors=True)
    return jsonify(ok=True)


# ----------------------------------------------------------------------------- pages
_CSS = """
:root{--bg:#f6f7fb;--card:#fff;--fg:#1d2230;--mut:#687087;--acc:#2f6bff;--ok:#178a4c;--bad:#c83a3a;--line:#e3e6ef}
@media (prefers-color-scheme:dark){:root{--bg:#12141b;--card:#1b1e28;--fg:#e8eaf2;--mut:#99a0b5;--acc:#6b95ff;--ok:#43c47f;--bad:#ff6b6b;--line:#2b3040}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.45 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
main{max-width:720px;margin:0 auto;padding:20px 16px 60px}h1{font-size:22px;margin:4px 0 16px}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:16px;margin-bottom:16px}
label{display:flex;gap:10px;align-items:center;margin:8px 0}input[type=number]{width:80px;padding:6px;border-radius:8px;border:1px solid var(--line);background:var(--bg);color:var(--fg)}
button,.btn{background:var(--acc);color:#fff;border:0;border-radius:10px;padding:10px 16px;font-size:15px;cursor:pointer;text-decoration:none;display:inline-block}
button.sec,.btn.sec{background:transparent;color:var(--acc);border:1px solid var(--line)}
#drop{border:2px dashed var(--line);border-radius:12px;padding:28px;text-align:center;color:var(--mut);cursor:pointer}
#drop.on{border-color:var(--acc);color:var(--acc)}
.job{display:flex;flex-direction:column;gap:6px;padding:12px 0;border-top:1px solid var(--line)}.job:first-child{border-top:0}
.row{display:flex;justify-content:space-between;gap:10px;align-items:center;flex-wrap:wrap}.name{font-weight:600;word-break:break-all}
.mut{color:var(--mut);font-size:14px}.bar{height:8px;background:var(--line);border-radius:5px;overflow:hidden}.bar>i{display:block;height:100%;background:var(--acc)}
.done{color:var(--ok)}.failed{color:var(--bad)}video{width:100%;max-height:60vh;border-radius:10px;background:#000;margin-top:6px}
"""

INDEX_HTML = """<!doctype html><html><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Watermark Remover</title><style>""" + _CSS + """</style></head><body><main>
<div class=row><h1>Watermark Remover</h1><a class="btn sec" href="/logout">Log out</a></div>
<div class=card>
 <div id=drop>Tap to choose videos or images, or drop them here<input id=file type=file accept="video/*,image/*" multiple hidden></div>
 <label><input type=checkbox id=remove checked> Remove the Gemini watermark</label>
 <label><input type=checkbox id=logo> Add The Claudetoons logo (videos), opacity <input type=number id=opacity value=20 min=1 max=100>%</label>
 <label>Keep file under <input type=number id=maxmb value=29 min=5 max=2000> MB</label>
 <div id=up class=mut></div>
</div>
<div class=card><div class=row><b>Your files</b><span class=mut>Results are kept for 7 days</span></div><div id=jobs class=mut>Loading...</div></div>
</main><script>
const $=id=>document.getElementById(id), H={'X-Requested-With':'wmtool'};
const drop=$('drop'), file=$('file');
drop.onclick=()=>file.click();
drop.ondragover=e=>{e.preventDefault();drop.classList.add('on')};drop.ondragleave=()=>drop.classList.remove('on');
drop.ondrop=e=>{e.preventDefault();drop.classList.remove('on');send([...e.dataTransfer.files])};
file.onchange=()=>{send([...file.files]);file.value=''};
async function send(files){for(const f of files){await new Promise(res=>{const x=new XMLHttpRequest(),fd=new FormData();
 fd.append('file',f);fd.append('remove',$('remove').checked?'1':'0');fd.append('logo',$('logo').checked?'1':'0');
 fd.append('opacity',$('opacity').value);fd.append('max_mb',$('maxmb').value);
 x.open('POST','/api/upload');x.setRequestHeader('X-Requested-With','wmtool');
 x.upload.onprogress=e=>{$('up').textContent='Uploading '+f.name+' '+Math.round(e.loaded/e.total*100)+'%'};
 x.onload=()=>{$('up').textContent=x.status==200?'Uploaded '+f.name:'Upload failed: '+x.responseText;load();res()};
 x.onerror=()=>{$('up').textContent='Upload failed (network)';res()};x.send(fd)})}}
const esc=s=>String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
let open={};
async function load(){const r=await fetch('/api/jobs');if(r.status==401){location='/login';return}const js=await r.json();
 $('jobs').innerHTML=js.length?js.map(j=>{const p=Math.round((j.progress||0)*100);
 const st=j.state=='running'?'Working '+p+'%':j.state=='queued'?'Waiting in line':j.state=='done'?'Done, '+j.size_mb+' MB':'Failed: '+esc(j.error||'');
 return `<div class=job><div class=row><span class=name>${esc(j.name)}</span><span class="${j.state}">${st}</span></div>
 ${j.state=='running'||j.state=='queued'?`<div class=bar><i style="width:${p}%"></i></div>`:''}
 <div class="row mut"><span>${j.remove?'Watermark removed':'No removal'}${j.logo&&j.kind!='image'?' + logo '+j.opacity+'%':''}${j.note?' ('+esc(j.note)+')':''}</span>
 <span>${j.state=='done'?`<a class="btn" href="/api/jobs/${j.id}/download">Download</a> <button class=sec onclick="pv('${j.id}')">Preview</button>`:''}
 ${j.state!='running'?` <button class=sec onclick="del('${j.id}')">Delete</button>`:''} <a class=mut href="/api/jobs/${j.id}/log" target=_blank>log</a></span></div>
 ${open[j.id]?(j.kind=='image'?`<img style="width:100%;border-radius:10px;margin-top:6px" src="/api/jobs/${j.id}/download?view=1">`:`<video controls playsinline src="/api/jobs/${j.id}/download?view=1"></video>`):''}</div>`}).join(''):'No clips yet.'}
function pv(id){open[id]=!open[id];load()}
async function del(id){await fetch('/api/jobs/'+id+'/delete',{method:'POST',headers:H});load()}
load();setInterval(()=>{if(!Object.values(open).some(Boolean))load()},3000);
</script></body></html>"""

LOGIN_HTML = """<!doctype html><html><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Watermark Remover</title><style>""" + _CSS + """</style></head><body><main style="max-width:380px;padding-top:12vh">
<div class=card><h1>Watermark Remover</h1><form method=post><label><input type=password name=password placeholder=Password autofocus style="flex:1;padding:10px;border-radius:10px;border:1px solid var(--line);background:var(--bg);color:var(--fg)"></label>
<button style="width:100%">Log in</button></form><p class=failed>{{err}}</p></div></main></body></html>"""


def main():
    if not PASSWORD:
        raise SystemExit("set WMTOOL_PASSWORD first")
    from waitress import serve
    start_background()
    serve(app, host=os.environ.get("WMTOOL_HOST", "127.0.0.1"), port=int(os.environ.get("WMTOOL_PORT", "8090")),
          threads=8, max_request_body_size=4 * 1024 ** 3, channel_timeout=600)


if __name__ == "__main__":
    main()

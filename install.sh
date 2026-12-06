#!/usr/bin/env bash
# Claudetoons watermark remover - installer for Ubuntu 22.04 / 24.04 (also Debian 12).
#
#   sudo ./install.sh --domain wm.example.com           # real HTTPS certificate (Let's Encrypt), recommended
#   sudo ./install.sh                                   # no domain: HTTPS on the server's IP, self-signed
#
# Options:  --domain NAME   --password PASS   --port 8090   --keep-days 7
# Re-running it upgrades the app and keeps your password/jobs.
set -euo pipefail

DOMAIN=""; PASSWORD=""; PORT=8090; KEEP=7
while [ $# -gt 0 ]; do
  case "$1" in
    --domain) DOMAIN="$2"; shift 2;;
    --password) PASSWORD="$2"; shift 2;;
    --port) PORT="$2"; shift 2;;
    --keep-days) KEEP="$2"; shift 2;;
    -h|--help) sed -n '2,10p' "$0"; exit 0;;
    *) echo "unknown option $1"; exit 1;;
  esac
done
[ "$(id -u)" = 0 ] || { echo "Please run with sudo"; exit 1; }
SRC="$(cd "$(dirname "$0")" && pwd)"
APP=/opt/wmtool; DATA=/var/lib/wmtool; ETC=/etc/wmtool

echo "==> Installing system packages (ffmpeg, python, caddy)"
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq ffmpeg python3 python3-venv python3-pip curl iproute2 ca-certificates gnupg debian-keyring \
  debian-archive-keyring apt-transport-https >/dev/null
if ! command -v caddy >/dev/null; then
  if ! apt-get install -y -qq caddy >/dev/null 2>&1; then
    curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/gpg.key' | gpg --dearmor -o /usr/share/keyrings/caddy-stable-archive-keyring.gpg
    curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/debian.deb.txt' > /etc/apt/sources.list.d/caddy-stable.list
    apt-get update -qq && apt-get install -y -qq caddy >/dev/null
  fi
fi
# Need an ffmpeg with libx265 (HEVC). Check without a pipe (grep -q + pipefail gives false failures).
has_x265() { local e; e=$("$1" -hide_banner -encoders 2>/dev/null || true); [[ "$e" == *libx265* ]]; }
FFBIN=""
if command -v ffmpeg >/dev/null && has_x265 "$(command -v ffmpeg)" && command -v ffprobe >/dev/null; then
  FFBIN=""   # system ffmpeg is fine
else
  echo "==> System ffmpeg lacks libx265, installing a static ffmpeg build into /opt/wmtool/bin"
  case "$(uname -m)" in x86_64) ARCH=amd64;; aarch64|arm64) ARCH=arm64;; *) echo "unsupported CPU $(uname -m)"; exit 1;; esac
  apt-get install -y -qq xz-utils >/dev/null
  T=$(mktemp -d)
  curl -fL --retry 3 -o "$T/ff.tar.xz" "https://johnvansickle.com/ffmpeg/releases/ffmpeg-release-$ARCH-static.tar.xz"
  tar xJf "$T/ff.tar.xz" -C "$T"
  mkdir -p /opt/wmtool/bin
  install -m 755 "$T"/ffmpeg-*-static/ffmpeg "$T"/ffmpeg-*-static/ffprobe /opt/wmtool/bin/
  rm -rf "$T"
  has_x265 /opt/wmtool/bin/ffmpeg || { echo "static ffmpeg also lacks libx265"; exit 1; }
  FFBIN=/opt/wmtool/bin
fi
SVC_PATH="${FFBIN:+$FFBIN:}/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"

echo "==> Installing the app to $APP"
id wmtool >/dev/null 2>&1 || useradd --system --home "$DATA" --shell /usr/sbin/nologin wmtool
mkdir -p "$APP" "$DATA/jobs" "$ETC"
rm -rf "$APP/wmtool"; cp -r "$SRC/wmtool" "$APP/"; cp "$SRC/requirements.txt" "$APP/"
find "$APP" -name __pycache__ -prune -exec rm -rf {} +
[ -x "$APP/venv/bin/python" ] || python3 -m venv "$APP/venv"
"$APP/venv/bin/pip" install -q --upgrade pip
"$APP/venv/bin/pip" install -q -r "$APP/requirements.txt"
chown -R wmtool:wmtool "$DATA"

cat > /usr/local/bin/wmtool <<EOF
#!/bin/sh
PATH="$SVC_PATH" PYTHONPATH="$APP" exec "$APP/venv/bin/python" -m wmtool "\$@"
EOF
chmod 755 /usr/local/bin/wmtool

echo "==> Settings in $ETC/wmtool.env"
if [ ! -f "$ETC/wmtool.env" ]; then
  if [ -z "$PASSWORD" ]; then
    read -r -s -p "Choose a login password for the web page: " PASSWORD; echo
  fi
  [ ${#PASSWORD} -ge 8 ] || { echo "Password must be at least 8 characters"; exit 1; }
  umask 077
  cat > "$ETC/wmtool.env" <<EOF
WMTOOL_PASSWORD=$PASSWORD
WMTOOL_SECRET=$(head -c 32 /dev/urandom | base64 | tr -d '\n=+/')
WMTOOL_DATA=$DATA
WMTOOL_PORT=$PORT
WMTOOL_KEEP_DAYS=$KEEP
EOF
  chown root:wmtool "$ETC/wmtool.env"; chmod 640 "$ETC/wmtool.env"
elif [ -n "$PASSWORD" ]; then
  sed -i "s|^WMTOOL_PASSWORD=.*|WMTOOL_PASSWORD=$PASSWORD|" "$ETC/wmtool.env"
fi
PORT=$(grep -E '^WMTOOL_PORT=' "$ETC/wmtool.env" | cut -d= -f2)

echo "==> systemd service"
cat > /etc/systemd/system/wmtool.service <<EOF
[Unit]
Description=Claudetoons watermark remover (web app)
After=network.target

[Service]
User=wmtool
Group=wmtool
WorkingDirectory=$APP
EnvironmentFile=$ETC/wmtool.env
Environment=PATH=$SVC_PATH
ExecStart=$APP/venv/bin/python -m wmtool.web
Restart=on-failure
Nice=5
NoNewPrivileges=yes
PrivateTmp=yes
ProtectSystem=strict
ProtectHome=yes
ReadWritePaths=$DATA

[Install]
WantedBy=multi-user.target
EOF
systemctl daemon-reload
systemctl enable --now wmtool >/dev/null
systemctl restart wmtool

echo "==> HTTPS (Caddy)"
if [ -z "$DOMAIN" ]; then
  # serve HTTPS on every local IPv4 address (home/LAN servers) plus the public IP if there is one
  IPS=$(hostname -I 2>/dev/null | tr ' ' '\n' | grep -E '^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$' | grep -v '^127\.' || true)
  PUB=$(curl -fsS4 --max-time 5 https://api.ipify.org 2>/dev/null || true)
  IP=$(echo "$IPS" | head -1)
  SITE=""
  for a in $IPS $PUB; do case ",$SITE," in *"https://$a,"*) ;; *) SITE="${SITE:+$SITE, }https://$a";; esac; done
  [ -n "$SITE" ] || SITE="https://localhost"
  TLS="tls internal"
else
  SITE="$DOMAIN"; TLS=""
fi
if [ -f /etc/caddy/Caddyfile ] && ! grep -q "wmtool" /etc/caddy/Caddyfile; then
  cp /etc/caddy/Caddyfile "/etc/caddy/Caddyfile.before-wmtool.$(date +%s)"
fi
systemctl stop caddy 2>/dev/null || true
# Is a port already taken by another program (apache, nginx, ...)? Then use a free alternative.
busy() { [ -n "$(ss -ltnH "sport = :$1" 2>/dev/null)" ]; }
who() { ss -ltnpH "sport = :$1" 2>/dev/null | grep -o 'users:(("[^"]*' | head -1 | cut -d'"' -f2; }
HTTPS_PORT=443; HTTP_PORT=80
if busy 443; then
  OWNER=$(who 443)
  for p in 8443 9443 10443; do busy $p || { HTTPS_PORT=$p; break; }; done
  echo "    Port 443 is used by another program (${OWNER:-unknown}), using port $HTTPS_PORT instead"
fi
if busy 80; then
  for p in 8080 8081 8880; do busy $p || { HTTP_PORT=$p; break; }; done
fi
GLOBAL=""
if [ "$HTTPS_PORT" != 443 ] || [ "$HTTP_PORT" != 80 ]; then
  GLOBAL=$(printf '{\n\thttp_port %s\n\thttps_port %s\n}' "$HTTP_PORT" "$HTTPS_PORT")
  [ -n "$DOMAIN" ] && echo "    WARNING: Let's Encrypt needs ports 80 and 443 free for a domain certificate."
fi
SUFFIX=""; [ "$HTTPS_PORT" != 443 ] && SUFFIX=":$HTTPS_PORT"
if [ -z "$DOMAIN" ] && [ -n "$SUFFIX" ]; then
  SITE=$(echo "$SITE" | sed -E "s#(https://[0-9.]+|https://localhost)#\1$SUFFIX#g")
fi
cat > /etc/caddy/Caddyfile <<EOF
# wmtool - Claudetoons watermark remover
$GLOBAL
$SITE {
	$TLS
	encode gzip
	request_body {
		max_size 4GB
	}
	reverse_proxy 127.0.0.1:$PORT {
		transport http {
			read_timeout 30m
			write_timeout 30m
		}
	}
}
EOF
if ! caddy validate --config /etc/caddy/Caddyfile --adapter caddyfile >/tmp/wmtool-caddy-check.log 2>&1; then
  echo "Caddy config problem:"; tail -5 /tmp/wmtool-caddy-check.log; exit 1
fi
systemctl enable caddy >/dev/null 2>&1 || true
if ! systemctl restart caddy; then
  echo; echo "Caddy (HTTPS) failed to start. Its last messages:"
  journalctl -u caddy -n 30 --no-pager -o cat 2>/dev/null | grep -iE "error|bind|address|permission" | tail -8
  echo "Please send a screenshot of this to Claude."; exit 1
fi

if command -v ufw >/dev/null && [[ "$(ufw status 2>/dev/null)" == *"Status: active"* ]]; then
  ufw allow "$HTTP_PORT/tcp" >/dev/null; ufw allow "$HTTPS_PORT/tcp" >/dev/null
fi

sleep 2
if curl -fsS "http://127.0.0.1:$PORT/health" >/dev/null; then
  echo
  echo "Done. Open: ${DOMAIN:+https://$DOMAIN$SUFFIX}${DOMAIN:-https://$IP$SUFFIX}"
  [ -z "$DOMAIN" ] && echo "(The page also answers on: $SITE)"
  [ -z "$DOMAIN" ] && echo "(No domain given, so the browser will warn about the certificate once; choose 'Advanced > Proceed'.)"
  echo "Command line:  wmtool clean input.mp4 [output.mp4] [--logo]"
else
  echo "The app did not start. See: journalctl -u wmtool -n 50"; exit 1
fi

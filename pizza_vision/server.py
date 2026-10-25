"""Live preview + observation feed over HTTP (localhost by default).

GET  /                  live page: annotated stream + key numbers
GET  /stream.mjpg       annotated MJPEG stream
GET  /observation.json  latest observation (what a controller would consume)
GET  /frame.jpg         latest annotated frame;  /raw.jpg  latest camera frame
POST /snapshot?label=x  save the raw frame + observation under <snapshot_dir>/x/
POST /reason?q=text     ask the scene reasoner (VLM) about the latest frame; q is optional
GET  /reasoning.json    last reasoner result
GET  /health            frame rate, latency, last frame time
"""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

from . import overlay
from .perception import Perception

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Pizza vision live</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root{--bg:#111418;--panel:#1b2026;--text:#e8eaed;--muted:#9aa4ae;--ok:#3ecf8e;--warn:#f5a524;--bad:#f2555a}
body{margin:0;background:var(--bg);color:var(--text);font:14px/1.4 system-ui,sans-serif}
main{display:flex;flex-wrap:wrap;gap:12px;padding:12px}
img{max-width:100%;height:auto;border-radius:6px;background:#000}
section{background:var(--panel);border-radius:6px;padding:10px 12px;min-width:300px;flex:1}
h1{font-size:16px;margin:0 0 6px}h2{font-size:13px;margin:12px 0 4px;color:var(--muted);text-transform:uppercase;letter-spacing:.04em}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}td,th{padding:2px 6px;text-align:left;border-bottom:1px solid #2a3038}
.ok{color:var(--ok)}.warn{color:var(--warn)}.bad{color:var(--bad)}.muted{color:var(--muted)}
button,input{background:#262c33;color:var(--text);border:1px solid #39414b;border-radius:4px;padding:4px 8px}
</style></head><body><main>
<div style="flex:2;min-width:320px"><img id="view" src="/stream.mjpg" alt="live annotated camera view">
<div class="muted" id="cursor">hover the image for pixel coordinates (click copies them)</div></div>
<section><h1>Pizza vision <span class="muted" id="hdr"></span></h1>
<div id="banner" class="warn">ROBOT MOTION: DISABLED (perception only)</div>
<h2>Pizza</h2><div id="pizza"></div>
<h2>Placement targets</h2><table id="targets"></table>
<h2>Trays</h2><table id="trays"></table>
<h2>Missing / warnings</h2><div id="miss"></div>
<h2>Scene reasoner <span class="muted" id="rmodel"></span></h2>
<input id="q" placeholder="optional instruction / question" size="24"> <button id="rbtn" onclick="reason()">ask</button>
<div id="reason" class="muted">not asked yet</div>
<h2>Save test frame</h2><input id="label" value="baseline" size="14"> <button onclick="snap()">save</button> <span id="saved" class="muted"></span>
<p class="muted">Raw JSON: <a href="/observation.json" style="color:#8ab4f8">/observation.json</a></p>
</section></main>
<script>
const f=(v,d=0)=>v==null?'–':Number(v).toFixed(d);
const cls=s=>s==='ok'?'ok':(s==='missing'?'bad':'warn');
const xy=p=>p&&p.table_mm?`(${f(p.table_mm[0])}, ${f(p.table_mm[1])}) ±${f(Math.max(...p.sigma_mm))}`:'–';
async function tick(){try{const o=await (await fetch('/observation.json')).json();
document.getElementById('hdr').textContent=`frame ${o.frame_id} · ${f(o.latency_ms)} ms · calib ${o.calibration.status}`;
const p=o.pizza;document.getElementById('pizza').innerHTML=`<span class="${cls(p.status)}">${p.status}</span> `+
(p.centre?`centre px (${f(p.centre.px[0])}, ${f(p.centre.px[1])}) · table ${xy(p.centre)} mm · Ø ${f(p.diameter_mm)} mm · conf ${f(p.confidence,2)}`:(p.reason||''));
document.getElementById('targets').innerHTML='<tr><th>name</th><th>px</th><th>table mm ±1σ</th><th></th></tr>'+o.targets.map(t=>
`<tr><td>${t.name}</td><td>${t.px?f(t.px[0])+', '+f(t.px[1]):'–'}</td><td>${t.table_mm?xy(t):'–'}</td><td class="${t.valid&&!t.occluded_by_arm?'ok':'warn'}">${t.valid?(t.occluded_by_arm?'under arm':(t.occupied_by?'occupied':'free')):'missing'}</td></tr>`).join('');
document.getElementById('trays').innerHTML='<tr><th>ingredient</th><th>status</th><th>pick point mm</th><th>conf</th></tr>'+o.trays.map(t=>
`<tr><td>${t.ingredient}</td><td class="${cls(t.status)}">${t.status}</td><td>${t.pick_point?xy(t.pick_point):'–'}</td><td>${f(t.confidence,2)}</td></tr>`).join('');
document.getElementById('miss').innerHTML=(o.missing.length?'<span class="bad">missing: '+o.missing.join(', ')+'</span><br>':'<span class="ok">nothing missing</span><br>')+o.warnings.map(w=>'<span class="warn">'+w+'</span>').join('<br>');
}catch(e){document.getElementById('hdr').textContent='(no data)';}}
const view=document.getElementById('view'),cur=document.getElementById('cursor');let lastPx='';
function px(e){const r=view.getBoundingClientRect();const u=(e.clientX-r.left)*view.naturalWidth/r.width;
const v=(e.clientY-r.top)*view.naturalHeight/r.height;return [u,v];}
view.addEventListener('mousemove',e=>{const [u,v]=px(e);const h=view.naturalHeight-44;
lastPx=`[${u.toFixed(0)}, ${v.toFixed(0)}]`;cur.textContent=v<h?`image px ${lastPx}`:'(status bar)';});
view.addEventListener('click',()=>{if(lastPx&&navigator.clipboard)navigator.clipboard.writeText(lastPx);cur.textContent+=' - copied';});
async function snap(){const l=document.getElementById('label').value||'unlabelled';
const r=await (await fetch('/snapshot?label='+encodeURIComponent(l),{method:'POST'})).json();document.getElementById('saved').textContent=r.saved||r.error;}
const esc=s=>String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
function showReason(r){const el=document.getElementById('reason');if(!r||!r.schema){el.innerHTML=r?'<span class="bad">'+esc(r.error)+'</span>':'not asked yet';return;}
const c=r.check,p=r.plan||{},n=r.next_action;document.getElementById('rmodel').textContent=`${r.model} · frame ${r.frame_id} · ${(r.latency_ms/1000).toFixed(1)} s`;
const bad=(c.trays||[]).filter(t=>!t.agree).map(t=>`${t.ingredient} tray holds ${t.model_says}`);
el.innerHTML=Object.entries(r.errors||{}).map(([k,v])=>`<div class="bad">${k} failed: ${esc(v)}</div>`).join('')+
(p.scene_summary?`<div>${esc(p.scene_summary)}</div>`:'')+
(c.trays?`<div class="${bad.length?'bad':'ok'}">${bad.length?esc(bad.join('; ')):'tray labels confirmed ('+c.trays.length+')'}</div>`:'')+
('over_workspace' in c?`<div class="${c.over_workspace?'bad':(c.person_at_table?'warn':'ok')}">${c.over_workspace?'over workspace: ':(c.person_at_table?'person at table: ':'workspace clear')}${esc(c.what||'')}</div>`+
(c.detector_missed.length?`<div class="warn">detector missed tray: ${esc(c.detector_missed.join(', '))}</div>`:''):'')+
`<div>next: <b>${n.ingredient?esc(n.ingredient)+' → '+esc(n.target):'none'}</b> <span class="${n.valid?'ok':'warn'}">${n.valid?'valid':esc(n.reason||'')}</span></div>`+
`<div class="muted">${esc(p.reason||'')}</div>`+(p.answer?`<div>answer: ${esc(p.answer)}</div>`:'');}
async function reason(){const b=document.getElementById('rbtn');b.disabled=true;document.getElementById('reason').textContent='asking…';
try{showReason(await (await fetch('/reason?q='+encodeURIComponent(document.getElementById('q').value),{method:'POST'})).json());}
catch(e){document.getElementById('reason').textContent='request failed';}b.disabled=false;}
fetch('/reasoning.json').then(r=>r.ok?r.json():null).then(showReason).catch(()=>{});
setInterval(tick,500);tick();
</script></body></html>"""


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


class LiveService:
    def __init__(
        self,
        source,
        perception: Perception,
        snapshot_dir: Path,
        jsonl: Path | None = None,
        window: bool = False,
        max_fps: float = 15.0,
        reasoner=None,
    ):
        self.source, self.perception = source, perception
        self.reasoner = reasoner
        self.reason_lock = threading.Lock()  # one model call at a time
        self.reasoning = None
        self.snapshot_dir = Path(snapshot_dir)
        self.jsonl = open(jsonl, "a") if jsonl else None
        self.window = window
        self.min_dt = 1.0 / max_fps
        self.cond = threading.Condition()
        self.jpeg = None
        self.raw = None
        self.obs = None
        self.seq = 0
        self.stop = threading.Event()
        self.times: list[float] = []

    def process_loop(self):
        last_n = -1
        while not self.stop.is_set():
            t_start = time.time()
            try:
                frame, t, n = self.source.latest()
            except StopIteration:
                break
            if n == last_n:
                time.sleep(0.005)
                continue
            last_n = n
            obs = self.perception.observe(frame, t)
            dbg = self.perception.last_debug
            vis = overlay.draw(frame, obs, dbg.get("cam"), dbg.get("arm_mask"))
            ok, jpg = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 80])
            with self.cond:
                self.jpeg, self.raw, self.obs = jpg.tobytes(), frame, obs
                self.seq += 1
                self.times = (self.times + [time.time()])[-30:]
                self.cond.notify_all()
            if self.jsonl:
                self.jsonl.write(json.dumps(obs, default=_json_default) + "\n")
                self.jsonl.flush()
            if self.window:
                cv2.imshow("pizza vision (q to quit)", vis)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    self.stop.set()
            dt = time.time() - t_start
            if dt < self.min_dt:
                time.sleep(self.min_dt - dt)

    def fps(self) -> float:
        t = self.times
        return (len(t) - 1) / (t[-1] - t[0]) if len(t) > 2 and t[-1] > t[0] else 0.0

    def snapshot(self, label: str) -> dict:
        with self.cond:
            raw, obs = self.raw, self.obs
        if raw is None:
            return {"error": "no frame yet"}
        safe = "".join(ch for ch in label if ch.isalnum() or ch in "-_") or "unlabelled"
        d = self.snapshot_dir / safe
        d.mkdir(parents=True, exist_ok=True)
        stem = time.strftime("%Y%m%d-%H%M%S") + f"-{obs['frame_id']:06d}"
        cv2.imwrite(str(d / f"{stem}.png"), raw)
        (d / f"{stem}.json").write_text(json.dumps(obs, default=_json_default, indent=1))
        return {"saved": str(d / f"{stem}.png")}

    def reason(self, question: str | None) -> tuple[int, dict]:
        from .reasoner import ReasonerError

        if self.reasoner is None:
            return 503, {"error": "reasoner off (see the message `live` printed at startup)"}
        with self.cond:
            raw, jpg, obs = self.raw, self.jpeg, self.obs
        if raw is None:
            return 503, {"error": "no frame yet"}
        vis = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        with self.reason_lock:
            try:
                res = self.reasoner.reason(obs, raw, vis, question or None)
            except ReasonerError as e:
                return 502, {"error": str(e)}
            self.reasoning = res
        return 200, res


def make_handler(svc: LiveService):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, ctype, body: bytes):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/":
                return self._send(200, "text/html; charset=utf-8", PAGE.encode())
            if path == "/observation.json":
                with svc.cond:
                    obs = svc.obs
                body = json.dumps(obs or {"error": "no frame yet"}, default=_json_default).encode()
                return self._send(200 if obs else 503, "application/json", body)
            if path in ("/frame.jpg", "/raw.jpg"):
                with svc.cond:
                    data = svc.jpeg if path == "/frame.jpg" else svc.raw
                    obs = svc.obs
                if data is None:
                    return self._send(503, "text/plain", b"no frame yet")
                if path == "/raw.jpg":
                    data = cv2.imencode(".jpg", data, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
                # which frame this is, so recorders can pair it with /observation.json
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Frame-Id", str(obs["frame_id"] if obs else -1))
                self.send_header("X-Timestamp", str(obs["timestamp"] if obs else 0))
                self.end_headers()
                self.wfile.write(data)
                return
            if path == "/raw_with_observation":
                with svc.cond:
                    raw, obs = svc.raw, svc.obs
                if raw is None or obs is None:
                    return self._send(503, "text/plain", b"no frame yet")
                jpg = cv2.imencode(".jpg", raw, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()
                head = json.dumps(obs, default=_json_default).encode()
                # one response, one frame: [8-byte JSON length][JSON][JPEG]
                body = len(head).to_bytes(8, "big") + head + jpg
                return self._send(200, "application/octet-stream", body)
            if path == "/reasoning.json":
                res = svc.reasoning
                body = json.dumps(res or {"error": "not asked yet"}, default=_json_default)
                return self._send(200 if res else 404, "application/json", body.encode())
            if path == "/health":
                with svc.cond:
                    obs = svc.obs
                body = {
                    "ok": obs is not None,
                    "fps": round(svc.fps(), 2),
                    "frame_id": obs["frame_id"] if obs else None,
                    "latency_ms": obs["latency_ms"] if obs else None,
                    "age_s": round(time.time() - obs["timestamp"], 2) if obs else None,
                }
                return self._send(200, "application/json", json.dumps(body).encode())
            if path == "/stream.mjpg":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                seq = -1
                try:
                    while not svc.stop.is_set():
                        with svc.cond:
                            svc.cond.wait_for(
                                lambda: svc.seq != seq or svc.stop.is_set(), timeout=2
                            )
                            jpg, seq = svc.jpeg, svc.seq
                        if jpg is None:
                            continue
                        self.wfile.write(
                            b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                            + str(len(jpg)).encode()
                            + b"\r\n\r\n"
                            + jpg
                            + b"\r\n"
                        )
                except (BrokenPipeError, ConnectionResetError):
                    pass
                return
            self._send(404, "text/plain", b"not found")

        def do_POST(self):
            u = urlparse(self.path)
            if u.path == "/snapshot":
                label = parse_qs(u.query).get("label", ["unlabelled"])[0]
                return self._send(200, "application/json", json.dumps(svc.snapshot(label)).encode())
            if u.path == "/reason":
                q = parse_qs(u.query).get("q", [""])[0].strip()
                code, res = svc.reason(q)
                return self._send(
                    code, "application/json", json.dumps(res, default=_json_default).encode()
                )
            self._send(404, "text/plain", b"not found")

    return Handler


def serve(svc: LiveService, host: str, port: int):
    httpd = ThreadingHTTPServer((host, port), make_handler(svc))
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    print(
        f"live view: http://{host}:{port}/   observations: http://{host}:{port}/observation.json",
        flush=True,
    )
    try:
        svc.process_loop()  # main thread: OpenCV windows must live here
    except KeyboardInterrupt:
        pass
    finally:
        svc.stop.set()
        with svc.cond:
            svc.cond.notify_all()
        httpd.shutdown()
        httpd.server_close()

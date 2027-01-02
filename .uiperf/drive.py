"""Runs one page of Studio with a fake API and a fake agent stream, in WebKitGTK (python3-gi) or Chromium (playwright), and records what each painted frame showed.
drive.py --repo R --dist D --engine gtk|chromium --zoom Z --scene default|expand|manual --out FILE.json"""
import argparse, json, os, random, re, subprocess, sys, threading, time, functools
from pathlib import Path
from urllib.parse import urlparse
ap = argparse.ArgumentParser(); A = ap.add_argument
A("--repo"); A("--dist"); A("--engine", default="gtk"); A("--zoom", type=float, default=1); A("--scene", default="default"); A("--rounds", type=int, default=20); A("--turns", type=int, default=20); A("--seed", type=int, default=1); A("--out"); A("--reattach", type=int, default=1); A("--dsf", type=int, default=1); A("--shot-index", type=int); z = ap.parse_args()
sys.path.insert(0, z.repo + "/tests/studio")
import _area_matrix as am
R = random.Random(z.seed)
if z.scene == "sib":
    am.CODE = "\n".join(f"value_{k} = compute({k})  # line {k}" for k in range(900)) + "\n"; am.PARA = "\n\n".join([am.PARA] * 4)
def d(x, fin=None): return {"id": "gate", "object": "chat.completion.chunk", "created": 0, "model": am.STUB_MODEL, "choices": [{"index": 0, "delta": x, "finish_reason": fin}]}
W = am.PARA.split(" ")
def words(n): return " ".join(R.choice(W) for _ in range(n)) + " "
def stream(rounds):
    out = [[50, d({"role": "assistant"})]]; k = 0
    for i in range(rounds):
        for j in range(R.choice([6, 15, 40])): out.append([R.choice([0, 15, 30, 60]), d({"reasoning_content": words(5) + ("\n\n" if j % 9 == 8 else "")})])
        if R.random() < .6:
            for j in range(R.choice([3, 10, 25])): out.append([R.choice([0, 20, 40]), d({"content": words(4)})])
            out.append([10, d({"content": "\n\n"})])
        for _ in range(R.choice([1, 1, 2, 3])):
            k += 1; name = R.choice(["python", "terminal", "web_search", "browser_drag", "browser_click"]); lines = R.choice([1, 4, 15, 40]); res = "\n".join(words(6) for _ in range(lines))
            arg = {"python": {"code": "\n".join(f"x{q} = {q} * 2" for q in range(R.choice([2, 8, 20])))}, "terminal": {"command": f"ls dir{k}"}, "web_search": {"query": words(4)}}.get(name, {"x": k, "y": 2})
            out.append([R.choice([30, 200, 500]), {"type": "tool_status", "content": f"Using tool: {name}"}]); out.append([10, {"type": "tool_start", "tool_name": name, "tool_call_id": f"c{k}", "arguments": arg}])
            if name in ("python", "terminal"):
                for q in range(0, min(lines, 12), 3): out.append([R.choice([40, 120]), {"type": "tool_output", "tool_name": name, "tool_call_id": f"c{k}", "text": words(6) + "\n" + words(6) + "\n"}])
            out.append([R.choice([40, 400, 1000]), {"type": "tool_end", "tool_name": name, "tool_call_id": f"c{k}", "result": res}]); out.append([5, {"type": "tool_status", "content": ""}])
        out.append([R.choice([50, 300, 900]), d({"content": ""})])
    out += [[30, d({"content": words(5)})] for _ in range(20)]; return out + [[20, d({}, "stop")]]
prefs = {"default": {}, "expand": {"thinkingVisibility": "auto", "toolVisibility": "auto"}, "manual": {"autoScrollWhileGenerating": False}, "wheel": {}, "drag": {}, "sib": {"thinkingVisibility": "expanded", "toolVisibility": "expanded"}}[z.scene]
cfg = {"scene": z.scene, "name": Path(z.out).stem, "frames": stream(z.rounds), "reattach": z.reattach and z.scene not in ("wheel", "drag"), "shotIndex": z.shot_index, "storage": {"unsloth_auth_token": am.auth_token(), "unsloth_auth_refresh_token": "r", "unsloth_window_material": am.material_storage(am.app_modes()[0]["set"]), "theme": "light", "unsloth_chat_preferences": json.dumps({"state": prefs, "version": 1})}}
api = am.Api(z.turns); api.bodies["/api/chat/messages:batch"] = None; finished = threading.Event(); shots = []
inject = (Path(__file__).parent / "inject.js").read_text()
html = (Path(z.dist) / "index.html").read_text().replace("<head>", "<head><script>window.__cfg=" + json.dumps(cfg).replace("<", "\\u003c") + ";\n" + inject + "</script>", 1); assert "__cfg" in html
class H(am._SpaHandler):
    def send(self, code, body, kind="application/json"):
        self.send_response(code); self.send_header("Content-Type", kind); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def body(self): return self.rfile.read(int(self.headers.get("Content-Length") or 0))
    def any(self):
        p = urlparse(self.path).path; b = self.body()
        if p == "/__done": Path(z.out).write_bytes(b); self.send(200, b"{}"); finished.set(); return
        if p == "/__shot": self.send(200, b"{}"); shots.append(1); return
        if p.startswith(("/api/", "/v1/")):
            tid = api.rec["id"]
            if p == "/api/chat/messages:batch": o = {"messagesByThreadId": {tid: api.msgs}}
            elif self.command == "GET" and p in api.bodies: o = api.bodies[p]
            elif self.command == "PUT" and p.startswith(f"/api/chat/threads/{tid}/messages"): o = {}
            else: return self.send(404, b"{}")
            return self.send(200, json.dumps(o).encode())
        if self.command != "GET": return self.send(404, b"{}")
        if p == "/" or not (Path(self.directory) / p.lstrip("/")).is_file(): return self.send(200, html.encode(), "text/html; charset=utf-8")
        super().do_GET()
    do_GET = do_POST = do_PUT = do_PATCH = do_DELETE = any
srv = am.AppServer(("127.0.0.1", 0), functools.partial(H, directory=z.dist)); threading.Thread(target=srv.serve_forever, daemon=True).start()
url = f"http://127.0.0.1:{srv.server_address[1]}/chat?thread={api.rec['id']}"; limit = time.time() + 1000; png = z.out[:-5] + ".png"
if z.engine == "gtk":
    import gi; gi.require_version("Gtk", "3.0"); gi.require_version("WebKit2", "4.1")
    from gi.repository import Gtk, WebKit2, GLib
    win = Gtk.Window(); win.set_default_size(*map(int, os.environ.get("WIN", "1440x900").split("x"))); v = WebKit2.WebView(); v.set_zoom_level(z.zoom); v.get_settings().set_enable_write_console_messages_to_stdout(True); win.add(v); win.show_all(); v.load_uri(url); print("WebKitGTK", WebKit2.get_major_version(), WebKit2.get_minor_version(), WebKit2.get_micro_version(), "zoom", v.get_zoom_level(), flush=True)
    def tick():
        if shots: shots.clear(); subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "x11grab", "-video_size", os.environ.get("SCREEN", "1440x900"), "-i", os.environ["DISPLAY"], "-frames:v", "1", png]); act = {"wheel": "xdotool mousemove 760 300 sleep 0.3 click 4 sleep 0.05 click 4", "drag": "xdotool mousemove 1436 %d sleep 0.3 mousedown 1 sleep 0.1 mousemove_relative -- 0 -40 sleep 0.1 mousemove_relative -- 0 -60 sleep 0.2 mouseup 1" % 870}.get(z.scene); act and subprocess.Popen("sleep 1; " + act, shell=True)
        if finished.is_set() or time.time() > limit: Gtk.main_quit(); return False
        return True
    GLib.timeout_add(200, tick); Gtk.main()
else:
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:   # browser zoom in Chromium is layout zoom; the device scale factor goes through the same path
        b = getattr(pw, z.engine).launch(headless=True); p = b.new_context(viewport={"width": round(1440 / z.zoom), "height": round(900 / z.zoom)}, device_scale_factor=z.zoom).new_page(); p.on("pageerror", lambda e: print("pageerror", str(e)[:300])); p.goto(url)
        while not finished.is_set() and time.time() < limit:
            p.wait_for_timeout(200)
            if shots: shots.clear(); p.screenshot(path=png)
        b.close()
print("finished" if finished.is_set() else "TIMED OUT", z.out, flush=True); sys.exit(0 if finished.is_set() else 1)

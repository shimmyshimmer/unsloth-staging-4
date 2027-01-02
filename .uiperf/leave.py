"""Can a reader leave the bottom while a reply streams? Real Studio page, fake API, real input events.
leave.py --repo R --dist D --engine chromium|webkit|firefox --arm A --reps N --out F.json"""
import argparse, functools, json, random, sys, threading, time
from pathlib import Path
from urllib.parse import urlparse
ap = argparse.ArgumentParser(); A = ap.add_argument
for n in ("repo", "dist", "engine", "arm", "out"): A("--" + n)
A("--reps", type=int, default=5); A("--only", default=""); A("--headed", type=int, default=0); A("--channel", default=None); z = ap.parse_args()
sys.path.insert(0, z.repo + "/tests/studio")
import _area_matrix as am
R = random.Random(7); W = am.PARA.split(" "); words = lambda n: " ".join(R.choice(W) for _ in range(n)) + " "
d = lambda x: {"id": "g", "object": "chat.completion.chunk", "created": 0, "model": am.STUB_MODEL, "choices": [{"index": 0, "delta": x, "finish_reason": None}]}
def prose():   # about 120 tokens a second: a change in every frame
    out = []
    for i in range(6000): out.append([8, d({"content": words(1) + ("\n\n" if i % 90 == 89 else "")})])
    return out
def cards():
    out = []
    for k in range(400):
        out += [[R.choice([15, 30]), d({"reasoning_content": words(5)})] for _ in range(R.choice([6, 15]))]
        out += [[20, {"type": "tool_start", "tool_name": "terminal", "tool_call_id": f"c{k}", "arguments": {"command": f"ls {k}"}}]]
        out += [[60, {"type": "tool_output", "tool_name": "terminal", "tool_call_id": f"c{k}", "text": words(6) + "\n"}] for _ in range(3)]
        out += [[100, {"type": "tool_end", "tool_name": "terminal", "tool_call_id": f"c{k}", "result": words(20)}]]
        out += [[20, d({"content": words(3)})] for _ in range(8)]
    return out
def quiet(): return [[20, d({"content": words(4)})] for _ in range(20)] + [[20, {"type": "tool_start", "tool_name": "terminal", "tool_call_id": "q", "arguments": {"command": "sleep 90"}}], [180000, d({"content": "x"})]]
STREAMS = {"prose": prose(), "cards": cards(), "quiet": quiet()}
api = am.Api(30); api.bodies["/api/chat/messages:batch"] = None
INJ = """(() => { const C = window.__cfg; if (!sessionStorage.__s) { sessionStorage.__s = 1; localStorage.clear(); for (const k in C.storage) localStorage.setItem(k, C.storage[k]); }
  const real = window.fetch.bind(window), T = (ms) => new Promise((r) => setTimeout(r, ms)); window.__sent = 0; window.__over = false;
  window.fetch = (i, o) => { const u = typeof i === "string" ? i : i instanceof URL ? i.href : i.url; if (!/\\/v1\\/chat\\/completions(\\?|$)/.test(u)) return real(i, o);
    let stop = false; o && o.signal && o.signal.addEventListener("abort", () => { stop = true; }); window.__sent++; const e = new TextEncoder();
    return Promise.resolve(new Response(new ReadableStream({ async start(c) { for (const [ms, f] of C.frames) { await T(ms); if (stop) return; c.enqueue(e.encode("data: " + JSON.stringify(f) + "\\n\\n")); } window.__over = true; c.enqueue(e.encode("data: [DONE]\\n\\n")); c.close(); } }), { status: 200, headers: { "Content-Type": "text/event-stream" } })); };
  window.__vp = () => document.querySelector(".aui-thread-viewport");
  window.__st = () => { const v = __vp(); return { d: Math.round(v.scrollHeight - v.scrollTop - v.clientHeight), f: v.hasAttribute("data-aui-following"), top: Math.round(v.scrollTop), w: v.offsetWidth - v.clientWidth, over: __over }; }; })();"""
cur = {"s": "prose"}
class H(am._SpaHandler):
    def send(self, code, body, kind="application/json"):
        self.send_response(code); self.send_header("Content-Type", kind); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def any(self):
        p = urlparse(self.path).path; self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if p.startswith(("/api/", "/v1/")):
            tid = api.rec["id"]
            if p == "/api/chat/messages:batch": o = {"messagesByThreadId": {tid: api.msgs}}
            elif self.command == "GET" and p in api.bodies: o = api.bodies[p]
            elif self.command == "PUT" and p.startswith(f"/api/chat/threads/{tid}/messages"): o = {}
            else: return self.send(404, b"{}")
            return self.send(200, json.dumps(o).encode())
        if self.command != "GET": return self.send(404, b"{}")
        if p == "/" or not (Path(self.directory) / p.lstrip("/")).is_file():
            pref = {"thinkingVisibility": "auto", "toolVisibility": "auto"} if cur["s"] == "cards" else {}
            cfg = {"frames": STREAMS[cur["s"]], "storage": {"unsloth_auth_token": am.auth_token(), "unsloth_auth_refresh_token": "r", "unsloth_window_material": am.material_storage(am.app_modes()[0]["set"]), "theme": "light", "unsloth_chat_preferences": json.dumps({"state": pref, "version": 1})}}
            html = (Path(z.dist) / "index.html").read_text().replace("<head>", "<head><script>window.__cfg=" + json.dumps(cfg).replace("<", "\\u003c") + ";\n" + INJ + "</script>", 1)
            return self.send(200, html.encode(), "text/html; charset=utf-8")
        super().do_GET()
    do_GET = do_POST = do_PUT = do_PATCH = do_DELETE = any
srv = am.AppServer(("127.0.0.1", 0), functools.partial(H, directory=z.dist)); threading.Thread(target=srv.serve_forever, daemon=True).start()
url = f"http://127.0.0.1:{srv.server_address[1]}/chat?thread={api.rec['id']}"
from playwright.sync_api import sync_playwright
def box(p): return p.evaluate("(() => { const r = __vp().getBoundingClientRect(); return [r.left, r.top, r.width, r.height]; })()")
def mid(p): b = box(p); p.mouse.move(b[0] + 30, b[1] + b[3] * .4)
def wheel(p): mid(p); p.mouse.wheel(0, -120)
def pad(p):
    mid(p)
    for _ in range(25): p.mouse.wheel(0, -3); p.wait_for_timeout(12)
def pad1(p):
    mid(p)
    for _ in range(30): p.mouse.wheel(0, -1); p.wait_for_timeout(12)
def touch(p):
    c = p.context.new_cdp_session(p); b = box(p); x, y = b[0] + 30, b[1] + 200; t = lambda k, yy: c.send("Input.dispatchTouchEvent", {"type": k, "touchPoints": [] if k == "touchEnd" else [{"x": x, "y": yy}]})
    t("touchStart", y)
    for i in range(1, 41): t("touchMove", y + 3 * i); p.wait_for_timeout(10)
    t("touchEnd", 0)
def key(k, n=1):
    def f(p):
        p.evaluate("(() => { document.activeElement && document.activeElement.blur(); const v = __vp(); if (!v.hasAttribute('tabindex')) v.tabIndex = -1; v.focus({ preventScroll: true }); })()")
        for _ in range(n): p.keyboard.press(k); p.wait_for_timeout(40)
    return f
def textkey(p): mid(p); b = box(p); p.mouse.click(b[0] + b[2] / 2, b[1] + 160); p.keyboard.press("PageUp")
def drag(step):
    def f(p):
        b = box(p); x = b[0] + b[2] - 7; y = b[1] + b[3] - 20; p.mouse.move(x, y); p.wait_for_timeout(60); p.mouse.down(); p.wait_for_timeout(60)
        for i in range(1, 60 // step + 1): p.mouse.move(x, y - i * step); p.wait_for_timeout(20)
        p.wait_for_timeout(100); p.mouse.up()
    return f
def track(p): b = box(p); p.mouse.click(b[0] + b[2] - 4, b[1] + b[3] * .3)
def find(p):
    p.keyboard.press("ControlOrMeta+KeyF"); i = p.locator(".find-bar-surface input").first; i.wait_for(timeout=5000); i.fill(FIND); p.wait_for_timeout(700)
    for _ in range(3): p.keyboard.press("Shift+Enter"); p.wait_for_timeout(120)
def rail(k):
    def f(p):
        m = p.locator("button[data-turn-id]"); n = m.count(); assert n > 3, "no rail"; m.nth(n - k if k > 0 else 0).dispatch_event("click")
    return f
def focus(p): p.evaluate("(() => { const v = __vp(), t = v.getBoundingClientRect().top; const b = [...v.querySelectorAll('[data-role] button, [data-role] a')].filter((e) => e.getBoundingClientRect().bottom < t - 60 && e.getBoundingClientRect().height); if (!b.length) throw new Error('no button above'); b[b.length - 1].focus(); })()")
def once(px): return lambda p: p.evaluate(f"__vp().scrollBy({{ top: -{px}, behavior: 'instant' }})")
def smooth(p): p.evaluate("__vp().scrollBy({ top: -500, behavior: 'smooth' })")
def glide(px): return lambda p: p.evaluate(f"new Promise((r) => {{ let n = 0; const g = () => {{ __vp().scrollBy({{ top: -{px}, behavior: 'instant' }}); ++n < 45 ? setTimeout(g, 16) : r(); }}; g(); }})")
def middle(p):
    mid(p); b = box(p); p.mouse.click(b[0] + 30, b[1] + b[3] * .4, button="middle"); p.wait_for_timeout(80); p.mouse.move(b[0] + 30, b[1] + b[3] * .4 - 60); p.wait_for_timeout(1000); p.mouse.click(b[0] + 30, b[1] + b[3] * .4 - 60, button="middle")
def select(p):
    b = box(p); x = b[0] + b[2] / 2; p.mouse.move(x, b[1] + 150); p.mouse.down()
    for i in range(8): p.mouse.move(x - i * 3, b[1] + 130 - i * 20); p.wait_for_timeout(30)
    p.wait_for_timeout(900); p.mouse.up()
ACTS = {"none (must stay)": lambda p: None, "wheel": wheel, "trackpad 25x3px": pad, "trackpad 30x1px": pad1, "touch": touch, "PageUp": key("PageUp"), "ArrowUp x3": key("ArrowUp", 3), "Home": key("Home"), "Shift+Space": key("Shift+Space"), "click text, PageUp": textkey,
        "scroll bar drag": drag(6), "scroll bar slow drag": drag(1), "scroll bar track click": track, "find in page": find, "turn rail: first": rail(0), "turn rail: one turn up": rail(2), "focus on a button above": focus, "select text upwards": select, "middle click": middle,
        "unmarked 40px once": once(40), "unmarked 300px once": once(300), "unmarked smooth 500px": smooth, "unmarked glide 8px": glide(8), "unmarked glide 2px": glide(2)}
FIND = "Question"; out = []; fails = 0
with sync_playwright() as pw:
    kw = {"headless": not z.headed}
    if z.channel: kw["channel"] = z.channel
    if z.engine == "chromium": kw["ignore_default_args"] = ["--hide-scrollbars"]
    if z.engine == "firefox": kw["firefox_user_prefs"] = {"widget.gtk.overlay-scrollbars.enabled": False, "ui.useOverlayScrollbars": 0, "general.autoScroll": True, "middlemouse.paste": False}
    b = getattr(pw, z.engine).launch(**kw); print(z.arm, z.engine, b.version, flush=True)
    for s in STREAMS:
        cur["s"] = s; p = None
        def fresh():
            global p
            if p: p.context.close()
            p = b.new_context(viewport={"width": 1300, "height": 800}, **({"has_touch": True} if z.engine == "chromium" else {})).new_page(); p.on("pageerror", lambda e: print("pageerror", str(e)[:200])); p.goto(url); p.wait_for_function("document.querySelectorAll('[data-role]').length > 1", timeout=90000); p.wait_for_timeout(2500)
            p.locator("form textarea, form [contenteditable=true]").first.click(); p.keyboard.type("Go on."); p.keyboard.press("Enter"); p.wait_for_function("__sent > 0", timeout=20000); p.wait_for_timeout(2500)
        p = None; fresh()
        for a, act in ACTS.items():
            if z.only and z.only not in a: continue
            if a == "touch" and z.engine != "chromium": continue
            left = ok = 0; ends = []; err = ""
            for _ in range(z.reps):
                try:
                    if p.evaluate("__over || !__st().f && __sent > 1"): fresh()
                    p.evaluate("__vp().scrollTo({ top: __vp().scrollHeight, behavior: 'instant' })"); p.wait_for_timeout(350)
                    st = p.evaluate("__st()")
                    if st["d"] > 2 and not st["f"]: p.evaluate("__vp().scrollTo({ top: __vp().scrollHeight, behavior: 'instant' })"); p.wait_for_timeout(300)
                    p.wait_for_timeout(R.randint(0, 200)); act(p); p.wait_for_timeout(900); e1 = p.evaluate("__st()"); p.wait_for_timeout(500); e2 = p.evaluate("__st()")
                    ok += 1; l = not e2["f"] and e2["d"] > 2; left += l; ends.append(e2["d"])
                    if a == "find in page": p.keyboard.press("Escape")
                except Exception as e: err = str(e).split("\n")[0][:160]; fresh()
            out.append({"engine": z.engine, "arm": z.arm, "stream": s, "act": a, "left": left, "ok": ok, "ends": ends, "err": err, "gutter": st["w"] if ok else None}); print(json.dumps(out[-1]), flush=True); Path(z.out).write_text(json.dumps(out))
    b.close()

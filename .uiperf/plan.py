import base64, io, json, os, sys, time, urllib.parse
import psutil
def arm():
    a = sys.argv; d = a[a.index("--dist") + 1] if "--dist" in a else "?"; return "base" if d.endswith("base") or "_0" in d.rsplit("/", 1)[1] else "fix"
def say(*x): print("  ", arm(), *x, flush=True)
W = "river stone garden window market signal report quarter budget plan review north harbour paper engine cloud summer number result method sample value growth margin forecast delivery customer region team policy".split()
def pdf(pages):
    o = []; add = lambda b: (o.append(b), len(o))[1]; kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(pages))
    add(b"<</Type/Catalog/Pages 2 0 R>>"); add(f"<</Type/Pages/Count {pages}/Kids[{kids}]>>".encode()); add(b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>")
    for p in range(pages):
        s = "BT /F1 8 Tf\n" + "".join(f"1 0 0 1 {40 + 75 * c} {800 - 10 * l} Tm ({W[(p + l * 7 + c) % len(W)]} {W[(p * 3 + l + c * 5) % len(W)]}) Tj\n" for l in range(76) for c in range(7)) + "ET"; add(f"<</Type/Page/Parent 2 0 R/MediaBox[0 0 595 842]/Resources<</Font<</F1 3 0 R>>>>/Contents {5 + 2 * p} 0 R>>".encode()); add(f"<</Length {len(s)}>>stream\n{s}\nendstream".encode())
    b = b"%PDF-1.4\n"; at = []
    for i, x in enumerate(o): at.append(len(b)); b += f"{i + 1} 0 obj".encode() + x + b"endobj\n"
    x = len(b); return b + f"xref\n0 {len(o) + 1}\n0000000000 65535 f \n".encode() + b"".join(f"{a:010} 00000 n \n".encode() for a in at) + f"trailer<</Size {len(o) + 1}/Root 1 0 R>>\nstartxref\n{x}\n%%EOF".encode()
PDF = pdf(30)
HTML = "<!doctype html><title>log</title><body style='height:300px'>loop<script>let n = 0; const f = () => { console.log('frame ' + n++ + ' position ' + Math.sin(n).toFixed(4)); requestAnimationFrame(f); }; f();</script></body>"
CH = [dict(path=f"src/part{i % 6}/file{i}.py", status="modified", added=3, removed=1) for i in range(60)]
V = [3]
GIT = dict(writable=True, branch="main", head="a" * 40, remote=None, remoteUrl=None, published=False, upstream=None, ahead=0, behind=0, incoming=0, canUpdate=False, rewritten=False, mainBranch=True, replying=[], inUse=False, operation=None, conflicts=0, changed=60, hidden=0, large=[], secret=[], leftOut=0, hooks=False, identity=True, worktree=False, last=dict(sha="a" * 40, subject="First", undoable=False), stamps={c["path"]: "same" for c in CH})
PAGE = [HTML]; ENDS = HTML.replace("requestAnimationFrame(f); }; f()", "if (n < 420) requestAnimationFrame(f); }; f()")
def ends(p): PAGE[0] = ENDS; project(p)
def runs(p): PAGE[0] = HTML; project(p)
def project(p, turn=None):
    n = {"changes": 0}
    def h(r):
        u = urllib.parse.urlparse(r.request.url); q = urllib.parse.parse_qs(u.query); tail = u.path.split("/projects/")[1].split("/", 1)[1:]; tail = tail[0] if tail else ""; path = q.get("path", [""])[0]
        if r.request.method != "GET": return r.fallback()
        if tail == "files":
            e = [] if path else [dict(name=f"part{i}", kind="dir", hidden=False) for i in range(6)] + [dict(name=x, kind="file", size=1000, hidden=False) for x in ["doc.pdf", "page.html"] + [f"file{i}.py" for i in range(120)]]
            if path: e = [dict(name=f"in{i}.py", kind="file", size=9, hidden=False) for i in range(20)]
            return r.fulfill(json=dict(root="/repo", chosen=True, path=path, entries=e, truncated=False))
        if tail == "files/content": return r.fulfill(body=PDF if path.endswith(".pdf") else PAGE[0].encode() if path.endswith(".html") else b"print(1)\n", content_type="application/pdf" if path.endswith(".pdf") else "application/octet-stream")
        if tail == "changes" or tail == "files/changes" or tail.endswith("/changes"): n["changes"] += 1; return r.fulfill(json=dict(repo=True, branch="main", base=None, changes=[{**c, "added": V[0]} for c in CH], truncated=False))
        if "diff" in tail: return r.fulfill(json=dict(diff=f"--- a/{path}\n+++ b/{path}\n@@ -1,2 +1,2 @@\n a\n-b\n+c\n", binary=False, truncated=False))
        if tail == "git": return r.fulfill(json=GIT)
        return r.fallback()
    p.route("**/api/chat/projects/proj-0/**", h)
def tab(i, entry, title=""):
    k = entry["kind"]; key = f"surface:{entry['surface']}" if k == "surface" else f"internal:{entry['page']}" if k == "internal" else f"url:{entry['url']}" if k == "web" else None
    return dict(id=f"t{i}", chat="single:chat-0", history=[entry], index=0, title=title, favicon=None, openKey=key, zoom=1, customTitle=None, muted=False, pinnedId=None)
def tabs(*es, shown=0):
    t = [tab(i, e) for i, e in enumerate(es)]; s = dict(version=1, tabs=t, chats={"single:chat-0": dict(open=True, activeTabId=f"t{shown}", fullView=False, floating=False)}, shown="single:chat-0")
    return "if (window === top && !sessionStorage.getItem('unsloth_browser_tabs')) sessionStorage.setItem('unsloth_browser_tabs', %s);" % json.dumps(json.dumps(s))
S = lambda x: dict(kind="surface", surface=x)
go = lambda p, i: p.locator(f"[data-tab-id=t{i}]").click()
CHAT = "/chat?thread=chat-0"
WORKER = "window.__w = {}; { const f = Worker.prototype.postMessage; Worker.prototype.postMessage = function (m, ...a) { if (m && m.action) window.__w[m.action] = (window.__w[m.action] || 0) + 1; return f.call(this, m, ...a); }; }"
FILES = tabs(S("files"))
def openfile(p, name):
    r = p.locator(f"[data-project-row='{name}']:visible").first; r.scroll_into_view_if_needed(); r.click()
def pdf_step(p, i):
    openfile(p, "doc.pdf"); t0 = time.time(); p.wait_for_selector("[data-index='0'] .textLayer span", timeout=30000); ms = round((time.time() - t0) * 1000); p.wait_for_timeout(900)
    say("pdf open", i, "text after ms", ms, "worker", p.evaluate("(() => { const w = window.__w; window.__w = {}; return JSON.stringify([w.GetTextContent, w.GetOperatorList, w.GetPage]); })()"), "pages", p.locator("[data-index] canvas").count(), "canvas", p.evaluate("(() => { const c = document.querySelector('[data-index=\"0\"] canvas'); return c.width + 'x' + c.height + ' top ' + c.getBoundingClientRect().top; })()"), "text", p.evaluate("document.querySelector('[data-index=\"0\"] .textLayer').textContent.length"))
    p.keyboard.press("Escape"); p.locator("[role=tab][aria-selected=true] button[aria-label='Close tab']").click(); p.wait_for_timeout(300); go(p, 0)
def pdf_ready(p): p.wait_for_selector("[data-project-row='doc.pdf']", timeout=20000)
def scroll_ready(p): pdf_ready(p); openfile(p, "doc.pdf"); p.wait_for_selector("[data-index='0'] .textLayer span", timeout=30000); p.wait_for_timeout(1500); p.evaluate("window.__w = {}")
def scroll_step(p, i):
    y = p.evaluate("(d) => { let e = document.querySelector('[data-index]'); while (e && !(getComputedStyle(e).overflowY === 'auto' && e.scrollHeight > e.clientHeight)) e = e.parentElement; e.scrollTop = d ? 0 : 7000; return [e.scrollTop, e.scrollHeight]; }", i % 2); p.wait_for_timeout(1200)
    say("pdf scroll", i, y, "worker", p.evaluate("(() => { const w = window.__w; window.__w = {}; return JSON.stringify([w.GetTextContent, w.GetOperatorList]); })()"), "text layers", p.locator("[data-index] .textLayer:not(:empty)").count())
def hide_ready(p):
    go(p, 1); p.wait_for_selector("[data-project-row='doc.pdf']", timeout=20000)
    for k in range(5): p.locator(f"[data-project-row=part{k}]:visible").click(); p.wait_for_timeout(100)
    go(p, 0); p.wait_for_timeout(1500); go(p, 2); p.wait_for_timeout(800); say("mounted: file rows", p.locator("[data-project-row]").count(), "edit rows", p.locator("[data-edits-file]").count(), "visible rows", p.locator("[data-project-row]:visible, [data-edits-file]:visible").count())
FOCUS = "window.dispatchEvent(new Event('focus'))"
def show_step(p, i):
    c = []; on = lambda r: "/projects/proj-0/" in r.url and c.append(r.url.split("proj-0/")[1].split("?")[0]); p.on("request", on); V[0] = 100 + i
    for _ in range(3): p.evaluate(FOCUS); p.wait_for_timeout(300)
    hid = len(c); out = []
    # From the press on the tab: when the new number of added lines is on screen, and whether anything but numbers differs meanwhile.
    WAIT = """async (want) => { const box = document.querySelector('[data-slot=browser-panel]'), t0 = performance.now(), bare = (s) => s.replace(/[0-9]+/g, '#'); document.querySelector('[data-tab-id=t0]').click(); await new Promise((r) => requestAnimationFrame(r)); const first = bare(box.innerText); let fresh = 0, odd = 0; for (let k = 0; k < 90; k++) { const s = box.innerText; if (!fresh && s.includes(want)) fresh = performance.now() - t0; if (bare(s) !== first) odd++; await new Promise((r) => requestAnimationFrame(r)); } return [Math.round(fresh), odd, bare(box.innerText).length]; }"""
    out = p.evaluate(WAIT, f"+{V[0]}"); go(p, 1); p.wait_for_timeout(500); go(p, 2); p.wait_for_timeout(300); p.remove_listener("request", on); say("show again", i, "requests while hidden", hid, "after", len(c) - hid, "new number after ms, frames with other text, length", out)
def html_ready(p):
    pdf_ready(p); openfile(p, "page.html"); p.wait_for_timeout(2500); b = p.locator("button[aria-label*=onsole]:visible").first; b.click(); p.wait_for_timeout(6000); say("console rows", p.locator("section ol li").count(), p.locator("section ol li").last.inner_text())
def ended(top):
    def f(p):
        pdf_ready(p); openfile(p, "page.html"); p.wait_for_timeout(1200); p.locator("button[aria-label*=onsole]:visible").first.click(); p.wait_for_timeout(300)
        if top: p.evaluate("(t) => { document.querySelector('section ol').scrollTop = t; }", top)
        p.wait_for_timeout(9000); say("ended", p.evaluate("(() => { const o = document.querySelector('section ol'), r = o.getBoundingClientRect(); const li = [...o.children].find((e) => e.getBoundingClientRect().bottom > r.top + 1); return [o.children.length, o.scrollTop, li.innerText, Math.round(li.getBoundingClientRect().top - r.top)]; })()"))
    return f
def html_step(p, i):
    if i == 4: say("last rows", p.evaluate("[...document.querySelectorAll('section ol li')].slice(-2).map((e) => e.innerText)"), "scroll", p.evaluate("document.querySelector('section ol').scrollTop"))
HIST = "if (window === top) localStorage.setItem('unsloth_browser_history', JSON.stringify({ state: { history: Array.from({ length: 1000 }, (_, i) => ({ id: 'h' + i, url: 'https://site' + (i % 300) + '.example/' + 'path'.repeat(12) + i, title: 'A page about item ' + i, visitedAt: Date.now() - i * 60000 })), downloads: [], icons: Object.fromEntries(Array.from({ length: 300 }, (_, i) => ['site' + i + '.example', 'data:image/png;base64,' + 'A'.repeat(1900)])) }, version: 1 }));"
COST = "window.__s = [0, 0, 0]; if (window === top) { const f = JSON.stringify; JSON.stringify = function (...a) { const t = performance.now(); const r = f.apply(this, a); if (r && r.length > 20000) { window.__s[0]++; window.__s[1] += performance.now() - t; window.__s[2] += r.length; } return r; }; }"
def web(p): p.route("**/api/browser/fetch", lambda r: r.fulfill(headers={"X-Unsloth-Browser-Kind": "html", "content-type": "application/json"}, body=json.dumps(dict(url="https://example.com/", base="https://example.com/", refresh=None, html="<!doctype html><title>x</title><body>ticker<script>let n = 0; parent.postMessage({ source: 'unsloth-browser', type: 'loaded', title: 'start', favicon: '' }, '*'); setInterval(() => parent.postMessage({ source: 'unsloth-browser', type: 'title', title: 'Ticker ' + n++ }, '*'), 100);</script></body>"))))
def web_ready(p): p.wait_for_timeout(1500); say("tab", p.locator("[role=tab]").first.inner_text(), "visits", p.evaluate("JSON.parse(localStorage.getItem('unsloth_browser_history')).state.history.slice(0, 1).map((v) => v.url + ' ' + v.title)")); p.evaluate("window.__s = [0, 0, 0]")
def cost(what, last, extra=None):
    def f(p, i):
        if i == last: say(what, "large JSON: times, ms, characters", [round(x, 1) for x in p.evaluate("window.__s")], extra(p) if extra else "")
    return f
FRAMES = """window.__dec = 0; if (window === top) { const cb = window.createImageBitmap.bind(window); window.createImageBitmap = (...a) => { window.__dec++; return cb(...a); }; const ff = window.fetch.bind(window); let shots;
window.__draws = []; const tf = ImageBitmapRenderingContext.prototype.transferFromImageBitmap; ImageBitmapRenderingContext.prototype.transferFromImageBitmap = function (b) { window.__draws.push(performance.now()); return tf.call(this, b); };
window.__got = 0; window.fetch = async (u, o) => { const s = String(u && u.url || u); if (!s.includes('/api/editor-preview/')) return ff(u, o);
  if (s.includes('/frames')) { shots ??= await Promise.all([0, 1, 2, 3].map((k) => new Promise((ok) => { const c = document.createElement('canvas'); c.width = 1280; c.height = 720; const g = c.getContext('2d'); for (let i = 0; i < 400; i++) { g.fillStyle = `hsl(${(i * 37 + k * 20) % 360} 60% 50%)`; g.fillRect((i * 97) % 1280, (i * 53 + k * 9) % 720, 120, 80); } c.toBlob((b) => b.arrayBuffer().then((x) => ok(new Uint8Array(x))), 'image/jpeg', 0.8); }))); let t, n = 0;
    return new Response(new ReadableStream({ start(c) { t = setInterval(() => { const f = shots[n++ % 4], b = new Uint8Array(f.length + 4); new DataView(b.buffer).setUint32(0, f.length); b.set(f, 4); window.__got++; try { c.enqueue(b); } catch { clearInterval(t); } }, 16); }, cancel() { clearInterval(t); } })); }
  if (s.includes('/sessions/')) return new Response(o && o.method === 'DELETE' ? null : JSON.stringify({ id: 's1', editor: 'blender', pairing: 'abc' }), { status: o && o.method === 'DELETE' ? 204 : 201 }); return ff(u, o); }; }"""
cpu = [0, 0]
def used(): return sum(sum(q.cpu_times()[:2]) for q in psutil.Process().children(recursive=True) if "chrom" in q.name().lower() or "headless" in q.name().lower())
def editor_ready(hide):
    def f(p):
        p.get_by_role("button", name="Start preview").click(); [p.wait_for_timeout(200) for _ in range(100) if p.evaluate("window.__dec") < 30]; hide and go(p, 1); p.wait_for_timeout(800); say("editor canvas visible", p.locator("canvas[aria-label='Interactive editor viewport']").is_visible(), "frames", p.evaluate("[window.__got, window.__dec]")); p.evaluate("window.__got = window.__dec = 0"); cpu[:] = [used(), time.time()]
    return f
def editor_step(p, i):
    p.wait_for_timeout(1000)
    if i == 7:
        s = time.time() - cpu[1]; say("browser cpu, percent of a core", round(100 * (used() - cpu[0]) / s), "frames, decoded", p.evaluate("[window.__got, window.__dec]"), "over s", round(s, 1)); say("shown: ms since the last draw, ms to the next", p.evaluate("async () => { const t0 = performance.now(), n = window.__draws.length, last = window.__draws[n - 1]; document.querySelector('[data-tab-id=t0]').click(); while (window.__draws.length === n) await new Promise((r) => setTimeout(r, 1)); return [Math.round(t0 - last), Math.round(window.__draws[n] - t0)]; }")); p.wait_for_timeout(250); say("shown again, status", p.evaluate("document.querySelector('[data-slot=browser-panel]').innerText").replace("\n", " ")[:120])
AIM = "window.__a = 0; { const f = Document.prototype.elementsFromPoint; Document.prototype.elementsFromPoint = function (...a) { window.__a++; return f.apply(this, a); }; }"
def filed(n):
    def r(p):
        def h(q):
            if q.request.method != "GET": return q.abort()
            d = q.fetch().json(); d["sections"] = {f"sec{k}": dict(name=f"Section {k}", sort="updated") for k in range(4)}; d["sectionByChatId"] = {f"0000aaaa-bbbb-4ccc-8ddd-{i:012}": f"sec{i % 4}" for i in range(n)}; d["sectionOrder"] = [f"sec{k}" for k in range(4)] + [s for s in d.get("sectionOrder", []) if not s.startswith("sec")]; q.fulfill(json=d)
        n and p.route("**/api/chat/sidebar-sections", h)
    return r
ROW = "[data-sidebar=sidebar] [data-sidebar-row-key^='recents']"
def drag_ready(p):
    p.wait_for_timeout(1500); rows = p.locator("[data-sidebar=sidebar] [data-sidebar-row-key]"); keys = rows.evaluate_all("e => e.map((x) => x.dataset.sidebarRowKey)"); say("rows", len(keys), keys[:3], "sections", p.get_by_text("Section 0").count(), "query bytes", p.evaluate("window.__s"))
    r = rows.nth(len(keys) // 2); r.scroll_into_view_if_needed(); b = r.bounding_box(); p.x, p.y = b["x"] + b["width"] / 2, b["y"] + b["height"] / 2; p.mouse.move(p.x, p.y); p.mouse.down(); p.mouse.move(p.x, p.y + 12, steps=3); p.wait_for_timeout(300); say("dragging", p.locator(".sidebar-row-ghost").count()); p.evaluate("window.__s = [0, 0, 0]; window.__a = 0; window.__f = 0; const f = () => { window.__f++; requestAnimationFrame(f); }; f()")
def drag_step(p, i):
    p.mouse.move(p.x + i % 5, max(200, min(700, p.y + (i % 12 - 6) * 14)), steps=6)
    if i == 23: say("drag: hit tests, frames", p.evaluate("[window.__a, window.__f]"), "large JSON: times, ms, characters", [round(x, 1) for x in p.evaluate("window.__s")]); p.keyboard.press("Escape"); p.mouse.up()
def pick_step(p, i):
    rows = p.locator("[data-sidebar=sidebar] [data-sidebar-row-key]:visible"); rows.nth(3 + i % 6).click(); p.wait_for_timeout(500)
    if i == 9: say("pick: url", p.url.split("/")[-1], "large JSON: times, ms, characters", [round(x, 1) for x in p.evaluate("window.__s")])
def pick_ready(p): p.wait_for_timeout(1500); say("sections", p.get_by_text("Section 0").count()); p.evaluate("window.__s = [0, 0, 0]")
PLAN = {
 "pdf open": dict(route=CHAT, init=FILES + WORKER, routes=project, ready=pdf_ready, step=pdf_step, steps=5, gap=300),
 "pdf scroll back": dict(route=CHAT, init=FILES + WORKER, routes=project, ready=scroll_ready, step=scroll_step, steps=8, gap=100),
 "hidden tabs, focus": dict(route=CHAT, init=tabs(S("edits"), S("files"), dict(kind="newtab")), routes=project, ready=hide_ready, step=lambda p, i: p.evaluate(FOCUS), steps=20, gap=300),
 "hidden tabs, shown": dict(route=CHAT, init=tabs(S("edits"), S("files"), dict(kind="newtab")), routes=project, ready=hide_ready, step=show_step, steps=2, gap=100),
 "console ended, top": dict(route=CHAT, init=FILES, routes=ends, ready=ended(0), step=lambda p, i: None, steps=1, gap=100),
 "console ended, scrolled": dict(route=CHAT, init=FILES, routes=ends, ready=ended(400), step=lambda p, i: None, steps=1, gap=100),
 "canvas console": dict(route=CHAT, init=FILES, routes=runs, ready=html_ready, step=html_step, steps=5, gap=1000),
 "page title": dict(route=CHAT, init=tabs(dict(kind="web", url="https://example.com/")) + HIST + COST, routes=web, ready=web_ready, step=cost("titles", 9, lambda p: p.locator("[role=tab]").first.inner_text()), steps=10, gap=500),
 "editor hidden": dict(route=CHAT, init=tabs(dict(kind="internal", page="editor"), dict(kind="newtab")) + FRAMES, ready=editor_ready(True), step=editor_step, steps=8, gap=10),
 "editor shown": dict(route=CHAT, init=tabs(dict(kind="internal", page="editor"), dict(kind="newtab")) + FRAMES, ready=editor_ready(False), step=editor_step, steps=8, gap=10),
 "drag, none filed": dict(route=CHAT, init=AIM + COST, ready=drag_ready, step=drag_step, steps=24, gap=60),
 "drag, 2000 filed": dict(route=CHAT, init=AIM + COST, routes=filed(2000), ready=drag_ready, step=drag_step, steps=24, gap=60),
 "pick chat, 2000 filed": dict(route=CHAT, init=COST, routes=filed(2000), ready=pick_ready, step=pick_step, steps=10, gap=100),
}

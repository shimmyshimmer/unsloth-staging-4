import json, math, time
GIB = 1024 ** 3
def wave(i, k, lo, hi): return round(lo + (hi - lo) * (0.5 + 0.3 * math.sin(i / 7 + k) + 0.2 * math.sin(i / 2.3 + k * 2)), 2)
NAME = "NVIDIA RTX PRO 6000 Blackwell"
def gpu(i, g): return dict(index=g, index_kind="physical", visible_ordinal=g, name=NAME, memory_total_gb=96.0, vram_used_gb=wave(i, g, 20, 80), gpu_utilization_pct=wave(i, g + 3, 5, 99), temperature_c=wave(i, g + 5, 40, 78), power_draw_w=wave(i, g + 6, 90, 580), power_limit_w=600, pcie_link_gen=5, pcie_link_width=16)
def monitor(p):
    kept = {}; n = [0]
    def system(r):
        if "/api/system/" in r.request.url: return r.fallback()
        if "real" not in kept:
            try: kept["real"] = r.fetch().json()
            except Exception: return r.abort()
        n[0] += 1; i = n[0]; x = dict(kept["real"]); g = dict(available=True, backend="cuda", index_kind="physical", devices=[gpu(i, 0), gpu(i, 1)]); free = wave(i, 8, 60, 200)
        x.update(gpu=g, inference_gpu=g, device_backend="cuda", cpu=dict(logical_count=24, physical_count=24, usage_percent=wave(i, 1, 3, 90), frequency_mhz=4000), memory=dict(total_gb=256.0, available_gb=free, percent_used=100 - free / 2.56, process_used_mb=9000, process_tree_used_mb=12000, swap_total_gb=8, swap_used_gb=1)); r.fulfill(json=x)
    p.route("**/api/system", system); p.route("**/api/system?*", system)
    def live(r):
        i = n[0]; r.fulfill(json=dict(sampled_at=time.time(), interval_s=1.0, cpu=dict(name="AMD Threadripper 7965WX", temperature_c=wave(i, 2, 40, 80), per_core_percent=[wave(i, c, 0, 100) for c in range(24)], load_average=[4.2, 3.9, 3.1]), disk=dict(read_bytes_per_s=wave(i, 3, 0, 9e8), write_bytes_per_s=wave(i, 4, 0, 4e8)), network=dict(recv_bytes_per_s=wave(i, 5, 0, 9e7), sent_bytes_per_s=wave(i, 6, 0, 2e7)), process=dict(cpu_percent=4.0, threads=60, started_at=time.time() - 9000, processes=[]), software=None))
    p.route("**/api/system/live*", live)
    def history(r):
        if "/settings" in r.request.url: return r.fulfill(json=dict(enabled=True, step_s=10, keep_days=30, size_bytes=5_000_000, oldest_at=time.time() - 29 * 86400))
        q = dict(a.split("=") for a in r.request.url.split("?")[1].split("&")); w = float(q["window_s"]); points = int(q["points"]); step = max(10, w / points); now = time.time(); c = int(w / step)
        def one(j):
            v = dict(load=wave(j, 3, 5, 99), vram=wave(j, 0, 20, 80), temp=wave(j, 5, 40, 78), power=wave(j, 6, 90, 580)); up = {k: x * 1.05 for k, x in v.items()}
            return dict(t=now - (c - j) * step, cpu=wave(j, 1, 3, 90), cpu_temp=wave(j, 2, 40, 80), ram=wave(j, 8, 60, 200), decode=wave(j, 9, 0, 90), disk_read=wave(j, 3, 0, 9e8), disk_write=wave(j, 4, 0, 4e8), net_recv=wave(j, 5, 0, 9e7), net_sent=wave(j, 6, 0, 2e7), peak=dict(cpu=95, ram=220), gpus=[dict(v, key=f"gpu:physical:{g}:{NAME}", peak=up) for g in (0, 1)])
        r.fulfill(json=dict(now=now, bucket_s=step, samples=[one(j) for j in range(c)]))
    p.route("**/api/system/history*", history); p.route("**/api/system/history/**", history)
def seed(window, view="overview", floating=False, **more):
    s = {"unsloth_monitor_window": json.dumps(dict(state=dict(windowMs=window, customMinutes=None, refreshMs=1000), version=1)), "unsloth_monitor_view": view, "unsloth_monitor_overlay": json.dumps(dict(state=dict(isOpen=floating, showDetails=True, refreshMs=1000), version=1)), **more}
    return "(() => { const s = %s; for (const k in s) localStorage.setItem(k, s[k]); })()" % json.dumps(s)
CHARTS = """() => { const all = [...document.querySelectorAll('.monitor-page [role=img], [data-monitor-panel] [role=img]')].filter(e => e.querySelector('svg path')); const seen = all.filter(e => { const r = e.getBoundingClientRect(); return r.width && r.bottom > 0 && r.top < innerHeight; }); return `charts ${all.length}, on screen ${seen.length}, no size ${all.filter(e => !e.getBoundingClientRect().width).length}, longest path ${Math.max(0, ...all.map(e => e.querySelector('svg path').getAttribute('d').length))}`; }"""
def there(p): print("  ", p.evaluate(CHARTS), "| gpu cards", p.get_by_test_id("monitor-gpu").count(), "| cores", p.locator("[data-testid=monitor-cpu] [title^='Core ']").count())
# a chart kept still while out of sight must show the present state in the very frame that brings it back
BACK = """async () => { const card = [...document.querySelectorAll('[data-testid=monitor-gpu-power], [data-testid=monitor-gpu-temperature], [data-testid=monitor-io]')].at(-1); const d = () => card.querySelector('svg path').getAttribute('d'); const was = d(); card.scrollIntoView(); await new Promise(requestAnimationFrame); const shown = d(); const end = shown.length; await new Promise(requestAnimationFrame); return `top ${Math.round(card.getBoundingClientRect().top)}, changed by coming back: ${was !== shown}, same one frame later: ${shown === d()}, path ${end}`; }"""
def scrolled(p):
    there(p); p.evaluate("scrollTo(0, 0)"); p.wait_for_timeout(5300)
    print("   back in view:", p.evaluate(BACK)); a = CUR(p); p.wait_for_timeout(1300); print("   still live after that:", a != CUR(p))
CUR = lambda p: p.evaluate("[...document.querySelectorAll('[data-testid=monitor-gpu-power] svg path')].at(-1)?.getAttribute('d')")
rest = lambda p, i: None
def pointer(p):
    there(p); b = p.locator("[aria-label='Generation speed']").first.bounding_box(); p.box = b
def move(p, i): p.mouse.move(p.box["x"] + 20 + i * (p.box["width"] - 40) / 40, p.box["y"] + 40)
def moved(p, i):
    move(p, i)
    if i == 39: print("   hover label", p.evaluate("document.querySelector(\"[aria-label='Generation speed'] .bg-popover\")?.innerText.replace(/\\n/g, ' ')"))
def panel(p):
    p.mouse.move(700, 500)
    for b in p.locator("button[aria-label^='Open side panel']:visible").all():
        b.hover(); p.wait_for_timeout(700); m = p.locator(".browser-menu [role=menuitem]", has_text="Monitor")
        if m.count(): m.first.click(); break
        p.mouse.move(700, 500); p.wait_for_timeout(400)
    p.locator("[data-monitor-panel]").wait_for(timeout=15000); p.wait_for_timeout(3000); there(p)
    p.keyboard.press("Escape"); c = p.locator("button[aria-label^='Close side panel']:visible"); print("   close buttons", c.count()); c.count() and c.first.click(); p.wait_for_timeout(1500)
    print("   closed panel still mounted", p.locator("[data-monitor-panel]").count(), "on screen", p.evaluate("(() => { const e = document.querySelector('[data-monitor-panel]'); if (!e) return null; const r = e.getBoundingClientRect(); return [r.left, r.width, innerWidth, e.checkVisibility()]; })()"), "| floating monitor", p.locator("[class*=floating-monitor], [data-floating-monitor]").count())
REPOS = [f"unsloth/Model-{i}-GGUF" for i in range(5)]
def downloads(moving):
    def routes(p):
        n = {}
        p.route("**/api/hub/active-downloads*", lambda r: r.fulfill(json=dict(downloads=[dict(repo_id=x, variant="UD-Q4_K_XL", state="running", generation=1, transport="http") for x in REPOS])))
        p.route("**/api/hub/download-status*", lambda r: r.fulfill(json=dict(state="running", error=None, generation=1, attempt=1)))
        def progress(r):
            k = r.request.url.split("repo_id=")[1].split("&")[0]; n[k] = n.get(k, 0) + 1; got = 4 * GIB + (n[k] * 40_000_000 if moving else 0); r.fulfill(json=dict(downloaded_bytes=got, completed_bytes=0, complete_on_disk=False, expected_bytes=40 * GIB, progress=got / (40 * GIB), cache_path="/x", target_present=True, cache_measured=True))
        p.route("**/api/hub/gguf-download-progress*", progress); p.route("**/api/hub/download-progress*", progress)
    return routes
def rows(p): print("   download rows", p.locator(".hub-download-panel li").count(), "|", p.locator(".hub-download-panel").inner_text().replace("\n", " ")[:260])
last = lambda n: (lambda p, i: rows(p) if i == n - 1 else None)
H = 3_600_000
PLAN = {
 "overview, 1 hour, at rest": dict(route="/monitor", routes=monitor, init=seed(H), ready=there, step=rest, steps=20, gap=1000),
 "overview, 1 minute, at rest": dict(route="/monitor", routes=monitor, init=seed(60_000), wait=15000, ready=there, step=rest, steps=20, gap=1000),
 "detailed, 1 hour, at rest": dict(route="/monitor", routes=monitor, init=seed(H, "detailed"), ready=there, step=rest, steps=20, gap=1000),
 "detailed, 7 days, at rest": dict(route="/monitor", routes=monitor, init=seed(168 * H, "detailed"), ready=there, step=rest, steps=20, gap=1000),
 "detailed, scrolled back": dict(route="/monitor", routes=monitor, init=seed(H, "detailed"), ready=scrolled, step=rest, steps=5, gap=1000),
 "pointer over a chart": dict(route="/monitor", routes=monitor, init=seed(H), ready=pointer, step=moved, steps=40, gap=50),
 "closed panel, floating monitor": dict(route="/chat", routes=monitor, init=seed(H, floating=True), ready=panel, step=rest, steps=20, gap=1000),
 "5 downloads, moving": dict(route="/chat", routes=downloads(True), ready=rows, step=last(20), steps=20, gap=1000),
 "5 downloads, waiting": dict(route="/chat", routes=downloads(False), ready=rows, step=last(20), steps=20, gap=1000),
}

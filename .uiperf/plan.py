import array, base64, hashlib, json, math, random, sys, time, urllib.parse
def arm():
    a = sys.argv; d = a[a.index("--dist") + 1] if "--dist" in a else "?"; return "base" if d.endswith("base") or "_0" in d.rsplit("/", 1)[1] else "fix"
def say(*x): print("  ", arm(), *x, flush=True)
def wav(seconds, rate, seed):
    r = random.Random(seed); n = seconds * rate; a = array.array("h", bytes(2 * n)); lvl = 0.0
    for i in range(n):
        if i % (rate // 5) == 0: lvl = 0 if r.random() < 0.25 else r.random()
        a[i] = int(28000 * lvl * math.sin(i * (0.21 + 0.01 * seed)))
    b = a.tobytes(); return b"RIFF" + (36 + len(b)).to_bytes(4, "little") + b"WAVEfmt " + (16).to_bytes(4, "little") + (1).to_bytes(2, "little") + (1).to_bytes(2, "little") + rate.to_bytes(4, "little") + (2 * rate).to_bytes(4, "little") + (2).to_bytes(2, "little") + (16).to_bytes(2, "little") + b"data" + len(b).to_bytes(4, "little") + b
LONG = [wav(600, 8000, s) for s in range(2)]; SHORT = wav(90, 8000, 5)
TEXT = " ".join(["The morning train was late and nobody at the harbour knew why, so we walked."] * 12)
def clip(i, seconds, text=TEXT): return dict(id=f"audio:c{i}", name=f"c{i}.wav", fileName=f"c{i}.wav", source="generated", contentType="audio/wav", sizeBytes=9_600_044 if seconds > 300 else 1_440_044, createdAt=1767000000000 - i * 1000, updatedAt=1767000000000 - i * 1000, fileUrl=f"/api/fake/{i}.wav?s={seconds}", threadId=None, threadTitle=None, textOnly=False, favorite=False, folderId=None, openedAt=None, model=None, audio=dict(workflow="speak", role=None, groupId=None, durationS=seconds, model="kokoro", mode=None, variation=None, voiceName="af_heart"), media=dict(width=None, height=None, durationS=seconds, prompt=text, promptCut=False))
def video(i): return dict(id=f"video:v{i}", name=f"v{i}.mp4", fileName=f"v{i}.mp4", source="generated", contentType="video/mp4", sizeBytes=100000 + i, createdAt=1767000000000 - i * 1000, updatedAt=1767000000000 - i * 1000, fileUrl=f"/api/fake/v{i}.mp4", threadId=None, threadTitle=None, textOnly=False, favorite=False, folderId=None, openedAt=None, model=None, media=dict(width=768, height=512, durationS=4, prompt=f"a fox number {i} in the snow", promptCut=False))
PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==")
def lib(items):
    def r(p):
        def h(q):
            if q.request.method != "GET": return q.fallback()
            d = q.fetch(headers={k: v for k, v in q.request.headers.items() if k != "if-none-match"}).json(); d["items"] = [x for x in d["items"] if not x["id"].startswith(("audio:", "video:"))] + items; q.fulfill(json=d)
        p.route("**/api/library", h); p.route("**/api/library/items/thumbnail*", lambda q: q.fulfill(body=PNG, content_type="image/png"))
        p.route("**/api/library/items/stream-url*", lambda q: q.fulfill(json=dict(url="/api/fake/play.wav?s=90")))
        p.route("**/api/library/items/peaks*", lambda q: q.fulfill(json=dict(peaks=[abs(math.sin(k * 0.3)) for k in range(240)], seconds=90)))
        def f(q):
            u = urllib.parse.urlparse(q.request.url); s = "s=600" in u.query; n = u.path.rsplit("/", 1)[1].split(".")[0]; b = LONG[int(n) % 2] if s else SHORT; q.fulfill(body=b, content_type="audio/wav", headers={"accept-ranges": "none"})
        p.route("**/api/fake/**", f)
    return r
CL = [dict(id=f"g{i}", url=f"/api/fake/{i}.wav", prompt=f"{i} " + TEXT, model="kokoro", audio_type="kokoro_tts", sample_rate=24000, duration_s=9.0, created_at="2026-12-30T10:00:00Z", workflow="speak") for i in range(2000)]
ASK = []
def gallery(p):
    lib([clip(0, 90)])(p)
    def h(q):
        a = urllib.parse.parse_qs(urllib.parse.urlparse(q.request.url).query); n = int(a.get("limit", ["50"])[0]); b = a.get("before_id", [None])[0]; k = int(b[1:]) + 1 if b else 0; page = CL[k:k + n]; more = k + n < len(CL); ASK.append(k)
        q.fulfill(json=dict(audio=page, has_more=more, next_before_mtime=1.0 if more else None, next_before_id=page[-1]["id"] if more else None))
    p.route("**/api/inference/audio/gallery?*", h)
go = lambda p, to: p.evaluate("(p) => { history.pushState({}, '', p); dispatchEvent(new PopStateEvent('popstate', { state: {} })); }", to)
now = lambda p: p.evaluate("(() => { const s = ['.now-playing', '.simple-player'].map((c) => { const e = document.querySelector(c); return e && e.getClientRects().length ? c + ' ' + (e.textContent.match(/\\d+:\\d\\d( \\/ | of )\\d+:\\d\\d/) || [''])[0] : null; }); const w = document.querySelector('[aria-label=\"What it says\"]'); return JSON.stringify([s.filter(Boolean), w && w.querySelectorAll('span').length, location.pathname]); })()")
def play(p):
    p.locator("[data-open='audio:c0']:visible").first.click(); p.wait_for_timeout(1500); b = p.locator("main [aria-label^='Play ']:visible").first; say("press", b.get_attribute("aria-label")); b.click(); p.wait_for_timeout(1500); say("playing", now(p))
def away(p): play(p); go(p, "/chat"); p.wait_for_timeout(2500); say("away", now(p))
def look(p, i): i in (0, 4) and say("step", i, now(p))
def back(p, i):
    if i % 2: go(p, "/chat"); p.wait_for_timeout(1200); say("chat", now(p)); return
    go(p, "/audio"); first = p.evaluate("new Promise((d) => { const seen = []; const f = () => { const e = document.querySelector('.simple-player'); if (e && e.getClientRects().length) seen.push((e.textContent.match(/\\d+:\\d\\d of/) || [''])[0]); seen.length < 40 ? requestAnimationFrame(f) : d([...new Set(seen)].join(' ')); }; f(); })"); say("audio, times drawn in the first 40 frames", first, now(p))
TASKS = "window.__long = []; new PerformanceObserver((l) => { for (const e of l.getEntries()) window.__long.push(Math.round(e.duration)); }).observe({ entryTypes: ['longtask'] });"
def opened(p, i):
    p.evaluate("window.__long = []"); p.locator(f"[data-open='audio:c{i}']:visible").first.click(); p.wait_for_timeout(2600)
    d = p.evaluate("[...document.querySelectorAll('main svg path')].map((e) => e.getAttribute('d')).filter((d) => d && d.length > 1500).sort((a, b) => b.length - a.length)"); say("clip", i, "waves", [(len(x), hashlib.md5(x.encode()).hexdigest()[:8]) for x in d[:2]], "long tasks ms", sorted(p.evaluate("window.__long"), reverse=True)[:4])
def flip(p, i):
    if i % 2 == 0: p.evaluate("window.__long = []")
    p.locator(f"[data-open='audio:c{i}']:visible").first.click(); p.wait_for_timeout(120); i == 7 and (p.wait_for_timeout(5000), say("last long tasks", sorted(p.evaluate("window.__long"), reverse=True)[:6]))
TALK = "\u201cYou are late,\u201d said Anna. \u201cI know it, and that is not good for you,\u201d said Tom, and he sat down in the kitchen.\n"
def text(t): return "if (window === top && !localStorage.getItem('unsloth_last_prompt:audio')) localStorage.setItem('unsloth_last_prompt:audio', %s);" % json.dumps(t)
def field(p): b = p.locator("main textarea:visible").first; b.click(); p.keyboard.press("Control+End"); say("letters", b.evaluate("e => e.value.length"))
def typed(p, i):
    p.keyboard.type("and then it rains"[i % 17])
    if i == 19: p.wait_for_timeout(500); say("after", p.locator("main textarea:visible").first.evaluate("e => [e.value.length, e.value.slice(-20), e.selectionStart, e.style.height, localStorage.getItem('unsloth_last_prompt:audio').length].join('|')"), "|", p.locator("[data-testid=audio-composer]").evaluate("e => e.innerText.replace(/\\s+/g, ' ').slice(-160)"))
typing = lambda t: dict(route="/audio", init=text(t), ready=field, step=typed, steps=20, gap=200, routes=lib([clip(0, 90)]))
def returned(p, i): ASK.clear(); p.evaluate("document.dispatchEvent(new Event('visibilitychange')); setTimeout(() => window.dispatchEvent(new Event('focus')), 8)"); p.wait_for_timeout(3500); say("return", i, "gallery pages asked", len(ASK), "first pages", ASK.count(0))
JOBS = [dict(video_id=f"q{i}", status="queued", queue_position=i + 1, eta_seconds=None, prompt=f"a fox {i}", created_at=1767000000 + i, source="page", error=None, provider=None) for i in range(4)]
VIDS = [video(i) for i in range(2000)]
def queue(p): lib(VIDS)(p); p.route("**/api/inference/video/queue", lambda q: q.fulfill(json=dict(jobs=JOBS, running=[], failed_unseen=[])) if q.request.method == "GET" else q.fallback())
def wall(p): say("tiles", p.locator("[data-testid=media-wall] li").count(), "queue", p.get_by_text("a fox 2").count(), p.locator("main form").first.evaluate("e => e.parentElement.innerText.replace(/\\s+/g, ' ').slice(0, 120)"))
def steps(p):
    if p.get_by_test_id("create-panel").evaluate("e => e.hidden"): p.locator("[data-settings-button]:visible").first.click(); p.wait_for_timeout(700)
    s = p.get_by_role("slider", name="Steps").first; s.scroll_into_view_if_needed(); s.focus(); wall(p); say("slider", s.get_attribute("aria-valuenow"))
def slid(p, i): p.keyboard.press("ArrowRight" if i < 10 else "ArrowLeft"); i == 9 and say("slider", p.get_by_role("slider", name="Steps").first.get_attribute("aria-valuenow"))
def vtype(p): wall(p); p.locator("main textarea:visible").first.click()
def paused(p): away(p); p.locator(".now-playing button[aria-label^='Pause ']").first.click(); p.wait_for_timeout(500); say("paused", now(p), "at", p.evaluate("document.querySelector('.now-playing').getAttribute('style')"))
STREAM = "new Promise((d) => { const m = document.querySelector('[data-slot=sidebar-inset]'); const b = document.createElement('div'); b.style.cssText = 'position:absolute;left:300px;top:200px;width:400px'; m.append(b); let n = 0; const t = setInterval(() => { const s = document.createElement('span'); s.textContent = 'word '; b.append(s); if (++n === 60) { clearInterval(t); b.remove(); d(n); } }, 33); })"
def stream(p, i): p.evaluate(STREAM); i == 2 and say("at", p.evaluate("document.querySelector('.now-playing').getAttribute('style')"))
JPG = "data:image/jpeg;base64," + base64.b64encode(bytes(random.Random(1).randbytes(15000))).decode()
def running(p):
    lib(VIDS)(p); t0 = time.time()
    p.route("**/api/inference/video/generate-progress*", lambda q: q.fulfill(json=(lambda s: dict(active=True, phase="denoise", step=s, total=300, fraction=s / 300, eta_seconds=300 - s, preview=JPG if "preview=1" in q.request.url else None, preview_seq=s, video_id="run1"))(int(time.time() - t0))))
def hidden(p): say("pending", p.get_by_test_id("wall-pending").count()); go(p, "/chat"); p.wait_for_timeout(2000)
PLAN = {
 "playing, chat page shown": dict(route="/audio", routes=lib([clip(i, 90) for i in range(3)]), ready=away, step=look, steps=5, gap=2000),
 "playing, audio page shown": dict(route="/audio", routes=lib([clip(i, 90) for i in range(3)]), ready=play, step=look, steps=5, gap=2000),
 "going back and forth while playing": dict(route="/audio", routes=lib([clip(i, 90) for i in range(3)]), ready=away, step=back, steps=6, gap=1500),
 "open 10 minute clips": dict(route="/audio", routes=lib([clip(i, 600) for i in range(6)]), init=TASKS, ready=lambda p: say("rows", p.locator("[data-open^='audio:c']").count()), step=opened, steps=6, gap=100),
 "flip through 10 minute clips": dict(route="/audio", routes=lib([clip(i, 600) for i in range(8)]), init=TASKS, step=flip, steps=8, gap=50),
 "speak, 500 letters": typing((TALK * 9)[:500]),
 "speak, 20000 letters of talk": typing((TALK * 400)[:20000]),
 "speak, 100000 letters": typing(("The morning train was late and it is not the first time that you wait for it in the rain. " * 1200)[:100000]),
 "back to the window, 2000 clips": dict(route="/audio", routes=gallery, step=returned, steps=4, gap=300),
 "video, 4 waiting clips at rest": dict(route="/video", routes=queue, ready=wall, step=lambda p, i: None, steps=3, gap=6000, after=100),
 "video, steps slider, 2000 clips": dict(route="/video", routes=lib(VIDS), ready=steps, step=slid, steps=20, gap=120),
 "video, typing, 2000 clips": dict(route="/video", routes=lib(VIDS), ready=vtype, step=lambda p, i: p.keyboard.type("a green fox runs over"[i]), steps=20, gap=150),
 "chat streams under a paused player": dict(route="/audio", routes=lib([clip(0, 90)]), ready=paused, step=stream, steps=3, gap=300),
 "video run, chat page shown": dict(route="/video", routes=running, ready=hidden, step=lambda p, i: None, steps=3, gap=5000),
}

(() => {
  const C = window.__cfg;
  localStorage.clear();
  for (const k in C.storage) localStorage.setItem(k, C.storage[k]);
  window.__as = { why: "", ev: [], el: null, last: null };
  const T = (ms) => new Promise((r) => setTimeout(r, ms));
  const post = (path, body) => realFetch(path, { method: "POST", body: typeof body === "string" ? body : JSON.stringify(body) });
  const realFetch = window.fetch.bind(window);
  const errors = []; addEventListener("error", (e) => errors.push(String(e.message).slice(0, 200)));
  let sent = 0, done = false, kind = "", idx = 0, shotIdx = C.shotIndex ?? -1, snapped = false; const snap = () => { snapped = true; setTimeout(() => realFetch("/__shot", { method: "POST" }), 900); };
  window.fetch = (input, init) => {
    const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
    if (!/\/v1\/chat\/completions(\?|$)/.test(url)) return realFetch(input, init);
    const enc = new TextEncoder(); let stop = false; init && init.signal && init.signal.addEventListener("abort", () => { stop = true; });
    sent++;
    const body = new ReadableStream({ async start(c) {
      for (const [ms, f] of C.frames) { if (ms) await T(ms); if (stop) return; kind = f.type || "delta"; idx++; if (idx === shotIdx) snap(); c.enqueue(enc.encode("data: " + JSON.stringify(f) + "\n\n")); }
      c.enqueue(enc.encode("data: [DONE]\n\n")); c.close(); done = true; } });
    return Promise.resolve(new Response(body, { status: 200, headers: { "Content-Type": "text/event-stream" } }));
  };
  const until = async (f, ms, what) => { const t = performance.now(); while (!f()) { if (performance.now() - t > ms) throw new Error("timeout: " + what); await T(100); } };
  const rows = []; let lost = [], off = false;
  const chan = new MessageChannel();
  chan.port1.onmessage = () => {       // after the paint of this frame: layout is clean
    let el = window.__as.el; if (!el || !el.isConnected) { el = window.__as.el = document.querySelector(".aui-thread-viewport"); window.__as.last = null; } if (!el) return;
    { const f = el.hasAttribute("data-aui-following") ? 1 : 0, D = el.scrollHeight - el.scrollTop - el.clientHeight; if (window.__as.last === 1 && !f && D > 2 && !done && !off) window.__as.ev.push({ why: "scroll", was: false, t: Math.round(performance.now()), i: idx, d: Math.round(D) }); window.__as.last = f; }
    const sp = el.querySelector(":scope > .aui-scroll-stabilizer"); const us = el.querySelectorAll('[data-role="user"]'); const u = us[us.length - 1];
    const st = el.scrollTop, sh = el.scrollHeight, ch = el.clientHeight, now = performance.now();
    rows.push([+now.toFixed(1), +st.toFixed(2), sh, ch, sp ? +sp.getBoundingClientRect().height.toFixed(2) : -1, sp ? parseFloat(sp.style.getPropertyValue("--aui-scroll-stabilizer")) || 0 : -1, u ? +u.getBoundingClientRect().top.toFixed(2) : null, el.hasAttribute("data-aui-following") ? 1 : 0]);
    if (C.reattach && !off && window.__as.ev.length > lost.length) {  // following lost: note it, scroll back as the user would
      off = true; const e = window.__as.ev[window.__as.ev.length - 1]; e.kind = kind; if (shotIdx === -1 && !snapped) snap(); const n = window.__as.ev.length;
      setTimeout(() => { e.distLater = el.scrollHeight - el.scrollTop - el.clientHeight; e.button = !!document.querySelector(".aui-thread-scroll-to-bottom"); while (lost.length < n) lost.push(1); el.scrollTo({ top: el.scrollHeight, behavior: "instant" }); setTimeout(() => { off = false; }, 100); }, 1200);
    }
  };
  let rec = false; const loop = () => { if (!rec) return; chan.port2.postMessage(0); requestAnimationFrame(loop); };
  const sib = () => { const out = {};
    const probe = document.createElement("div"); probe.style.cssText = "position:absolute;left:0;top:0;visibility:hidden;width:100px"; document.body.append(probe);
    const mk = (css, vars = {}) => { const d = document.createElement("div"); d.style.cssText = css; for (const k in vars) d.style.setProperty(k, vars[k]); probe.append(d); const r = d.getBoundingClientRect(); const v = [+r.width.toFixed(2), +r.height.toFixed(2)]; d.remove(); return v; };
    for (const p of ["--aui-scroll-stabilizer", "--unsloth-fence-height", "--unsloth-chunk-estimate", "--thread-scrollbar-gutter", "--removed-body-scroll-bar-size", "--holiday-fade-top", "--holiday-fade-bottom", "--native-hole-x", "--native-hole-h", "--plain-unregistered"]) {
      out[p] = { set40: mk(`height:var(${p},0px)`, { [p]: "40px" })[1], initial: mk(`height:var(${p},0px)`)[1], intrinsic40: mk(`content-visibility:hidden;contain-intrinsic-size:auto var(${p})`, { [p]: "40px" })[1], calc: mk(`height:calc(var(${p},0px) + 10px)`, { [p]: "40px" })[1], rem: mk(`height:var(${p},0px)`, { [p]: "2rem" })[1] }; }
    const d = document.createElement("div"); d.style.cssText = "height:var(--holiday-fade-top)"; probe.append(d); try { const a = d.animate([{ "--holiday-fade-top": "0px" }, { "--holiday-fade-top": "40px" }], { duration: 1000, fill: "both" }); a.pause(); a.currentTime = 1000; out.animated40 = +d.getBoundingClientRect().height.toFixed(2); } catch (e) { out.animated40 = String(e); }
    probe.remove();
    out.attrs = [...document.documentElement.attributes].filter((a) => /containment|low-device|zoom/.test(a.name)).map((a) => a.name + "=" + a.value);
    out.supports = { cv: CSS.supports("content-visibility", "auto"), property: "CSSPropertyRule" in window }; out.dpr = devicePixelRatio; out.inner = [innerWidth, innerHeight]; out.ua = navigator.userAgent;
    const cs = document.querySelectorAll("[data-reasoning-chunk]"); out.chunks = [...cs].slice(0, 6).map((c) => [c.style.getPropertyValue("--unsloth-chunk-estimate"), +c.getBoundingClientRect().height.toFixed(1), getComputedStyle(c).contentVisibility, c.hasAttribute("data-settled")]);
    const fs = document.querySelectorAll("[data-unsloth-fence-paint],[data-unsloth-fence-windowed]"); out.fences = [...fs].slice(0, 6).map((c) => [c.style.getPropertyValue("--unsloth-fence-height"), +c.getBoundingClientRect().height.toFixed(1), getComputedStyle(c).contentVisibility, c.hasAttribute("data-unsloth-fence-windowed")]);
    return out; };
  const main = async () => {
    await until(() => document.querySelectorAll('[data-role]').length > 1, 120000, "thread"); await T(4000);
    const ta = document.querySelector("form textarea") || document.querySelector("form [contenteditable=true]"); if (!ta) throw new Error("no composer");
    const siblings = sib();
    if (C.scene === "sib") {
      const read = () => [...document.querySelectorAll("[data-unsloth-fence-windowed],[data-reasoning-chunk]")].map((c) => [c.hasAttribute("data-reasoning-chunk") ? "chunk" : "fence", c.style.getPropertyValue("--unsloth-chunk-estimate") || c.style.getPropertyValue("--unsloth-fence-height"), +c.getBoundingClientRect().height.toFixed(1), getComputedStyle(c).contentVisibility]);
      for (const b of document.querySelectorAll('[data-slot="reasoning-header"] button:not([data-slot="reasoning-trigger"])')) b.click(); await T(3000);
      const el = window.__as.el; const h0 = el.scrollHeight; const s0 = read(); const jumps = [];
      realFetch("/__shot", { method: "POST" }); await T(1500);
      for (let i = 0; i < 60; i++) {  // the reader scrolls up in steps of 120 px; the last row should move down by as much
        const u = [...document.querySelectorAll('[data-role="assistant"]')].pop(); const y = u.getBoundingClientRect().bottom, t = el.scrollTop; window.__as.ev.length || el.dispatchEvent(new WheelEvent("wheel", { deltaY: -1, bubbles: true })); el.scrollTop = t - 120; await T(120);
        const moved = u.isConnected ? u.getBoundingClientRect().bottom - y : null; jumps.push(moved === null ? null : Math.round(moved - Math.min(120, t))); if (el.scrollTop < 1) break; }
      await post("/__done", { name: C.name, rows: [], ev: [], errors, sib: s0.map((a) => [...a, 1]), jumps, heights: [h0, el.scrollHeight], siblings }); return;
    }
    ta.focus(); document.execCommand("insertText", false, "Go on, please."); await T(500);
    const key = (t) => ta.dispatchEvent(new KeyboardEvent(t, { key: "Enter", code: "Enter", keyCode: 13, which: 13, bubbles: true, cancelable: true })); key("keydown"); key("keyup");
    await until(() => sent > 0, 20000, "send"); window.__as.ev.length = 0; rec = true; requestAnimationFrame(loop);
     await until(() => done, 900000, "stream"); await T(2500); rec = false;
    await post("/__done", { name: C.name, rows, ev: window.__as.ev, errors, siblings, after: sib().chunks, prefs: localStorage.getItem("unsloth_chat_preferences") });
  };
  main().catch((e) => post("/__done", { name: C.name, error: String(e), errors, rows, ev: window.__as.ev, body: document.body ? document.body.innerText.slice(0, 500) : "" }));
})();

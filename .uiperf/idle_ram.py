"""Private memory of the Studio server for each page a person may open and leave: idle_ram.py --src TREE --dist DIR --work DIR [--only REGEX] [--wait 45]
Fresh server and home per case (the real page in Chromium, signed in). uss = what Windows Task Manager shows. Also: big packages loaded and who asked for them first."""
import argparse, json, os, re, shutil, socket, subprocess, sys, time, urllib.request
from pathlib import Path
import psutil
from playwright.sync_api import sync_playwright
ap = argparse.ArgumentParser(); A = ap.add_argument; A("--src", type=Path, required=True); A("--dist", type=Path, required=True); A("--work", type=Path, required=True); A("--only", default=""); A("--wait", type=int, default=45); A("--name", default="main"); a = ap.parse_args(); SRC = a.src.resolve(); W = a.work.resolve()
click = lambda p: p.locator(".aui-composer-input").first.click()
CASES = {"first start of the install": ("/chat", None), "chat page, not touched": ("/chat", None), "chat page, message box clicked": ("/chat", click), "library": ("/library", None), "images": ("/images", None), "audio": ("/audio", None), "hub": ("/hub", None), "monitor": ("/monitor", None), "video": ("/video", None), "train": ("/studio", None), "export": ("/export", None)}
def post(base, p, b, t=None): return json.load(urllib.request.urlopen(urllib.request.Request(base + p, data=json.dumps(b).encode(), headers={"Content-Type": "application/json", **({"Authorization": f"Bearer {t}"} if t else {})}), timeout=120))
def mem(P):
    kids = [q for q in P.children(recursive=True)]; m = P.memory_full_info(); return round(m.uss / 2**20), round(m.rss / 2**20), sum(round(q.memory_full_info().uss / 2**20) for q in kids if q.is_running()), len(kids)
with sync_playwright() as pw:
    br = pw.chromium.launch(headless=True)
    for label, (route, act) in CASES.items():
        if not re.search(a.only, label): continue
        home = W / re.sub("[^a-z]+", "_", label); shutil.rmtree(home, ignore_errors=True); (home / "user").mkdir(parents=True)
        env = {k: v for k, v in os.environ.items() if not re.search("TOKEN|API_KEY|SECRET", k) and not re.match("HF_|HUGGINGFACE|XDG_|TORCH_|UNSLOTH_", k)} | {"PYTHONPATH": os.pathsep.join([str(SRC), str(SRC / "studio/backend")]), "UNSLOTH_STUDIO_HOME": str(home), "UNSLOTH_HOME": str(home), "HF_HOME": str(home / "hf"), "PYTHONUTF8": "1", "UNSLOTH_DISABLE_STATS": "1", "RAM_DUMP": str(home / "dump")} | {k: v for k, v in os.environ.items() if k in ("UNSLOTH_STUDIO_TORCH_FACTS",)}
        with socket.socket() as k: k.bind(("127.0.0.1", 0)); port = k.getsockname()[1]
        base = f"http://127.0.0.1:{port}"; t0 = time.time(); srv = subprocess.Popen([sys.executable, str(Path(__file__).with_name("ram_wrap.py")), str(SRC / "studio/backend/run.py"), "--port", str(port), "--host", "127.0.0.1", "--frontend", str(a.dist.resolve())], env=env, cwd=str(home), stdout=open(home / "server.log", "w"), stderr=subprocess.STDOUT); P = psutil.Process(srv.pid)
        try:
            for _ in range(900):
                assert srv.poll() is None, (home / "server.log").read_text(errors="replace")[-1500:]
                try: urllib.request.urlopen(base + "/api/health", timeout=5).read(); break
                except Exception: time.sleep(0.4)
            p0 = (home / "auth/.bootstrap_password").read_text().strip(); tok = post(base, "/api/auth/login", {"username": "unsloth", "password": p0}); tok = post(base, "/api/auth/change-password", {"current_password": p0, "new_password": "idle-check-pass-1"}, tok["access_token"])
            LS = {"unsloth_auth_token": tok["access_token"], "unsloth_auth_refresh_token": tok["refresh_token"], "unsloth_chat_onboarding_done": "1", "unsloth_onboarding_done": "1"}
            ctx = br.new_context(viewport={"width": 1440, "height": 900}); ctx.add_init_script("(() => { const s = %s; for (const k in s) if (!localStorage.getItem(k)) localStorage.setItem(k, s[k]); })()" % json.dumps(LS)); page = ctx.new_page(); took = []; born = time.time(); os.environ.get('SHOW_REQ') and page.on('request', lambda r: '/api/' in r.url and print('   REQ', r.method, r.url.split('/api/')[1][:150], (r.post_data or '')[:400], flush=True)); page.on('requestfinished', lambda r: 'probe_media=true' in r.url and took.append((round(r.timing['responseEnd'] / 1000, 1), round(time.time() - born, 1)))); page.goto(base + route, wait_until="load", timeout=120000); page.wait_for_timeout(5000)
            if act: act(page)
            page.wait_for_timeout(a.wait * 1000); first = mem(P); page.screenshot(path=str(W / f"{a.name}_{home.name}.png")); page.goto(base + "/chat"); page.wait_for_timeout(15000); later = mem(P)
            (home / "dump.ask").write_text("1"); time.sleep(2); d = json.loads((home / "dump.json").read_text())
            print(f"{a.name:6} {label:32} | server {first[0]:5} MB private ({first[1]} working set), back on chat {later[0]:5} MB | helpers {later[2]} MB in {later[3]} | which models fit: {[f"{x[0]} s, known {x[1]} s after opening" for x in took]} | {d['modules']} modules, big: {' '.join(d['big'])}", flush=True)
            for k in ("torch", "transformers", "diffusers", "datasets", "pandas", "scipy"):
                if k in d["who"] and k in d["big"]: print(f"        {k} first asked by: " + " < ".join(reversed(d["who"][k][-7:])), flush=True)
            if label.startswith(("chat page, not", "first start")): print("        modules by package: " + ", ".join(f"{k} {n}" for k, n in d["top"]), flush=True)
            ctx.close()
        except Exception as e: print(f"!! {label}: {str(e)[:600]}", flush=True)
        finally:
            for q in [*P.children(recursive=True), P] if P.is_running() else []:
                try: q.kill()
                except psutil.Error: pass
            srv.wait()
    br.close()

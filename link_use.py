# SPDX-License-Identifier: AGPL-3.0-only
"""link_use.py up|down : the remote link of the installed Studio (UNSLOTH_HOME) on a throwaway machine, standard library only.
up:   a normal start without the link (ready, page, sign-in, state off, no cloudflared); then Start as in Settings; waits until the link is online; writes url.txt
down: waits until somebody from outside asked for /outside-probe; Stop; the link is off, cloudflared ended, the local page still works; a second normal start is again without a link"""
import json, os, re, secrets, subprocess, sys, time, urllib.error, urllib.request
WIN = os.name == "nt"; U = os.environ["UNSLOTH_HOME"]; PORT = 18971; B = "http://127.0.0.1:%d" % PORT; S = "link_state.json"; bad = []; LOG = "studio.log"
def step(n, ok, **k): ok or bad.append(n); print("LINK", "PASS" if ok else "FAIL", n, json.dumps(k, default=str)[:900], flush=True); return ok
def call(path, body=None, tok=None, t=30):
    h = {"Content-Type": "application/json", **({"Authorization": "Bearer " + tok} if tok else {})}
    try:
        with urllib.request.urlopen(urllib.request.Request(B + path, data=json.dumps(body).encode() if body is not None else None, headers=h), timeout=t) as r: d = r.read(); return r.status, (json.loads(d) if "json" in r.headers.get("content-type", "") else d.decode(errors="replace"))
    except urllib.error.HTTPError as e: return e.code, e.read().decode(errors="replace")[:400]
    except Exception as e: return 0, repr(e)[:300]
def log():   # on Windows the started Studio does not write into LOG: its own log files count too
    import glob; return "".join(open(f, encoding="utf-8", errors="replace").read() for f in [LOG, *sorted(glob.glob(os.path.join(U, "studio", "logs", "*.log")))] if os.path.exists(f))
def flared():
    try: o = subprocess.run(["tasklist"] if WIN else ["ps", "-eo", "args"], capture_output=True, text=True, errors="replace").stdout
    except Exception as e: return [repr(e)]
    return [l.strip()[:120] for l in o.splitlines() if "cloudflared" in l]
def exe():
    for p in (("studio", "bin", "unsloth.cmd"), ("studio", "bin", "unsloth.exe"), ("studio", "unsloth_studio", "Scripts", "unsloth.exe")) if WIN else (("studio", "bin", "unsloth"), ("studio", "unsloth_studio", "bin", "unsloth")):
        if os.path.exists(os.path.join(U, *p)): return os.path.join(U, *p)
def start():
    k = dict(creationflags=0x00000208) if WIN else dict(start_new_session=True); e = {x: y for x, y in os.environ.items() if x != "RUNNER_TRACKING_ID"}; t = time.time()
    p = subprocess.Popen([exe(), "studio", "-H", "127.0.0.1", "-p", str(PORT)], stdout=open(LOG, "ab"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env={**e, "PYTHONUTF8": "1"}, **k)
    while time.time() - t < 420 and call("/api/health", t=5)[0] != 200 and p.poll() is None: time.sleep(1)
    return p.pid, round(time.time() - t)
def normal(n, pw=None):
    n0 = len(log()); pid, s = start(); q, page = call("/")
    if pw is None:
        f = next(os.path.join(d, ".bootstrap_password") for d, _, fs in os.walk(U) if ".bootstrap_password" in fs); o = open(f).read().strip(); pw = "Link-" + secrets.token_urlsafe(16); tok = call("/api/auth/login", {"username": "unsloth", "password": o})[1]["access_token"]; call("/api/auth/change-password", {"current_password": o, "new_password": pw}, tok)
    r = call("/api/auth/login", {"username": "unsloth", "password": pw}); tok = r[1]["access_token"] if r[0] == 200 else None; q2, st = call("/api/settings/remote-access", tok=tok)
    step(n, q == 200 and "<html" in str(page).lower() and tok and q2 == 200 and st["state"] == "off" and not st["url"] and not flared() and "trycloudflare.com" not in log()[n0:], seconds_to_ready=s, page=q, state=st, cloudflared=flared()); return pid, pw, tok
def end(pid):
    subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True) if WIN else subprocess.run(["pkill", "-TERM", "-g", str(pid)]); t = time.time()
    while time.time() - t < 60 and call("/api/health", t=3)[0] == 200: time.sleep(1)
CP = os.path.join(U, "cand_password.txt")   # dev_use.py ran before and set the password
if sys.argv[1] == "normal": pid, _, _ = normal("normal start without the link", open(CP).read().strip() if os.path.exists(CP) else None); end(pid)
elif sys.argv[1] == "up":
    pid, pw, tok = normal("normal start without the link"); json.dump(dict(pid=pid, pw=pw), open(S, "w")); t = time.time(); q, r = call("/api/settings/remote-access/start", {}, tok, 60); step("Start is accepted", q == 200 and r["state"] in ("starting", "online"), http=q, answer=r); url = None; seen = []
    while time.time() - t < 1980:
        q, r = call("/api/settings/remote-access", tok=tok)
        if q == 200:
            k = (r["state"], r.get("waiting_for_address"))
            if not seen or tuple(seen[-1][1:]) != k: seen.append((round(time.time() - t), *k)); print("  after", *seen[-1], r.get("url"), r.get("error"), flush=True)
            if r["state"] == "online" and r["url"]: url = r["url"]; break
            if r["state"] in ("error", "off"): break
        time.sleep(5)
    step("the link comes online", url, seconds=round(time.time() - t), states=seen, url=url, error=r.get("error") if isinstance(r, dict) else r); open("url.txt", "w").write(url or "none")
else:
    s = json.load(open(S)); url = open("url.txt").read().strip(); t = time.time(); hit = False
    tok = call("/api/auth/login", {"username": "unsloth", "password": s["pw"]})[1]["access_token"]
    while url != "none" and time.time() - t < (300 if WIN else 900) and not hit: hit = "outside-probe" in log(); time.sleep(3)
    step("somebody from outside reached it", hit or WIN, seen_in_log=hit, seconds=round(time.time() - t)); time.sleep(20); q, r = call("/api/settings/remote-access/stop", {}, tok, 60); t = time.time()
    while time.time() - t < 60:
        q2, r2 = call("/api/settings/remote-access", tok=tok)
        if q2 == 200 and r2["state"] == "off" and not flared(): break
        time.sleep(1)
    step("Stop ends the link", q == 200 and q2 == 200 and r2["state"] == "off" and not r2["url"] and not flared(), http=q, seconds=round(time.time() - t), state=r2, cloudflared=flared()); q, page = call("/"); step("the local page works after Stop", q == 200 and "<html" in str(page).lower(), http=q); time.sleep(45)
    end(s["pid"]); pid, _, _ = normal("second normal start without the link", s["pw"]); end(pid)
print("LINK %s" % sys.argv[1], "FAIL %s" % bad if bad else "PASS", flush=True); sys.exit(bool(bad))

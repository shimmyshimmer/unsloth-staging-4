"""mimir_run.py --binary B --server S --model GGUF --out DIR: small tasks, headless, against llama-server; a proxy records every request."""
import argparse, http.client, json, os, re, signal, socket, subprocess, sys, tempfile, threading, time, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import rec, mtasks
ap = argparse.ArgumentParser(); A = ap.add_argument
A("--binary", required=True); A("--server", default=""); A("--url", default=""); A("--model", default=""); A("--ctx", type=int, default=32768); A("--claimed", type=int, default=-1, help="window told to the program; 0 = none, it must find it"); A("--seeds", default="1,2"); A("--tasks", default=",".join(mtasks.TASKS))
A("--think", type=int, default=0); A("--sampling", default='{"temperature":0.7,"top_p":0.8,"top_k":20,"min_p":0.0,"presence_penalty":1.5}'); A("--max-out", type=int, default=0); A("--limit", type=int, default=600); A("--budget-min", type=float, default=100); A("--out", required=True); a = ap.parse_args()
T0 = time.time(); os.makedirs(a.out, exist_ok=True); binary = os.path.abspath(a.binary); claimed = a.ctx if a.claimed < 0 else a.claimed
def port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p
srv = None
if a.url: P = int(a.url.rsplit(":", 1)[1])
else:
    P = port(); srv = subprocess.Popen([a.server, "-m", a.model, "--host", "127.0.0.1", "--port", str(P), "-c", str(a.ctx), "-np", "1", "-ngl", "99", "--jinja", "--no-webui", "-fa", "on", "--reasoning-format", "deepseek"], stdout=open(a.out + "/server.log", "w"), stderr=subprocess.STDOUT, env=dict(os.environ, LD_LIBRARY_PATH=os.path.dirname(a.server) + ":" + os.environ.get("LD_LIBRARY_PATH", "")), start_new_session=True)
    while True:
        if srv.poll() is not None or time.time() - T0 > 900: print("FATAL server", open(a.out + "/server.log").read()[-3000:]); sys.exit(3)
        try:
            if urllib.request.urlopen(f"http://127.0.0.1:{P}/health", timeout=5).status == 200: break
        except OSError: time.sleep(1)
R = None; SEED = 1
class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(s, *x): pass
    def go(s, data=None):
        c = http.client.HTTPConnection("127.0.0.1", P, timeout=1200); r = None; body = data
        if data is not None and "chat/completions" in s.path:
            q = json.loads(data); q["seed"] = SEED; q["timings_per_token"] = False; body = json.dumps(q).encode(); r = R.begin(q)
        try:
            c.request(s.command, s.path, body, {"Content-Type": "application/json"}); u = c.getresponse()
            s.send_response(u.status); s.send_header("Content-Type", u.getheader("Content-Type", "application/json")); s.send_header("Connection", "close"); s.end_headers()
            if r is not None and "event-stream" in u.getheader("Content-Type", ""):
                for line in u: s.wfile.write(line); s.wfile.flush(); R.feed(r, line.decode("utf-8", "replace").strip())
            else:
                b = u.read(); s.wfile.write(b)
                if r is not None: R.whole(r, b.decode("utf-8", "replace")); r["http"] = u.status
        except OSError as e:
            if r is not None: r["error"] = r.get("error") or repr(e)[:200]
        finally: s.close_connection = True; c.close()
    def do_GET(s): s.go()
    def do_POST(s): s.go(s.rfile.read(int(s.headers["Content-Length"])))
class S(ThreadingHTTPServer): daemon_threads = True
prox = S(("127.0.0.1", 0), H); threading.Thread(target=prox.serve_forever, daemon=True).start()
def one(task, seed):
    global R, SEED; R = rec.Rec(); SEED = seed; root = tempfile.mkdtemp(prefix="mr_"); d, ag = root + "/project", root + "/agent"; os.makedirs(d); os.makedirs(ag); prompt = mtasks.make(task, d, seed)
    body = dict(json.loads(a.sampling), chat_template_kwargs={"enable_thinking": bool(a.think)}); m = {"name": "m", "input": ["text"], "reasoning": bool(a.think), "bodyParams": body}
    if claimed: m["limit"] = {"context": claimed}
    if a.max_out: m.setdefault("limit", {})["output"] = a.max_out
    json.dump({"defaultProvider": "p", "defaultModel": "m"}, open(ag + "/settings.json", "w")); json.dump({"providers": {"p": {"name": "P", "baseUrl": f"http://127.0.0.1:{prox.server_port}/v1", "api": "openai-chat-completions", "auth": "none", "models": {"m": m}}}}, open(ag + "/models.json", "w"))
    env = {"HOME": root, "PATH": os.path.dirname(sys.executable) + ":" + os.environ["PATH"], "MIMIR_CODING_AGENT_DIR": ag, "MIMIR_MODELS_PATH": ag + "/none.json", "MIMIR_DISABLE_MODELS_FETCH": "1", "NO_PROXY": "127.0.0.1", "PYTHONDONTWRITEBYTECODE": "1", "LANG": "C.UTF-8"}
    t = time.time(); f = open(root + "/out.jsonl", "w"); p = subprocess.Popen([binary, "run", "--no-approve", "--output", "jsonl", "--run-timeout-seconds", str(a.limit), prompt], cwd=d, env=env, stdin=subprocess.DEVNULL, stdout=f, stderr=open(root + "/err.txt", "w"), start_new_session=True)
    try: p.wait(a.limit + 60)
    except subprocess.TimeoutExpired: pass
    try: os.killpg(p.pid, signal.SIGKILL)
    except ProcessLookupError: pass
    p.wait(); f.close(); s = time.time() - t; out = open(root + "/out.jsonl", errors="replace").read(); ev = []
    for x in out.splitlines():
        try: ev.append(json.loads(x))
        except ValueError: pass
    main = [r for r in R.reqs if json.dumps(R.blobs.get(r["tools"])) != "[]"]; last = main[-1] if main else dict(text="", think="", calls={}, finish=None)
    try: ok, note = {**mtasks.TASKS, **mtasks.STORY}[task][2](d, last["text"])
    except Exception as e: ok, note = False, "check " + repr(e)[:200]
    tools = []  # results as the model saw them
    for r in main:
        for h in r["msgs"]:
            b = R.blobs[h]
            if b.get("role") == "tool" and h not in [x[0] for x in tools]: tools.append((h, str(b.get("content"))))
    kinds = {}
    for _, c in tools:
        for k, rx in (("schema", r"Schema validation failed"), ("no such tool", r"There is no tool named"), ("edit no match", r"old_string (was )?not found|not in the file|does not (occur|match)"), ("edit several", r"old_string matches \d+ places"), ("path", r"File not found|does not exist|No such file"), ("exit code", r"exit code (?!0\b)-?\d+"), ("timeout", r"timed out"), ("cut call", r"did not run"), ("other error", r"^(Error|Failed|Invalid)")):
            if re.search(rx, c[:6000]): kinds[k] = kinds.get(k, 0) + 1; break
    row = dict(task=task, seed=seed, ok=bool(ok), note=str(note)[:300], s=round(s, 1), rc=p.returncode, requests=len(main), other=len(R.reqs) - len(main), calls=sum(len(r["calls"]) for r in main), several=sum(len(r["calls"]) > 1 for r in main), names={}, failed=kinds, empty=sum(not r["text"].strip() and not r["calls"] and r["finish"] == "stop" for r in main), cut=sum(r["finish"] == "length" for r in main), http=[r["http"] for r in main if r.get("http")], errors=[r["error"][:200] for r in main if r.get("error")][:3], prompt0=(main[0].get("usage") or {}).get("prompt_tokens") if main else None, prompt=max([(r.get("usage") or {}).get("prompt_tokens") or 0 for r in main] or [0]), new=sum((r.get("timings") or {}).get("prompt_n", 0) for r in R.reqs), cached=sum((r.get("timings") or {}).get("cache_n", 0) for r in R.reqs), written=sum((r.get("usage") or {}).get("completion_tokens") or 0 for r in R.reqs), last=dict(text=last["text"][-300:], think=len(last["think"]), finish=last["finish"]), narrowed=sum("Narrow the command" in c for _, c in tools), saved=sum("Full raw tool output" in c for _, c in tools), stderr=open(root + "/err.txt", errors="replace").read()[-300:], outcome=[e.get("outcome") for e in ev[-1:]], bad=[r.get("text", "")[:300] for r in main if (r.get("http") or 200) >= 400][:2])
    for r in main:
        for n, _ in r["calls"].values(): row["names"][n] = row["names"].get(n, 0) + 1
    R.save(f"{a.out}/{task}.{seed}.json", row=row, prompt=prompt); print("ROW " + json.dumps(row), flush=True)
sizes = None
try:
    for seed in map(int, a.seeds.split(",")):
        for task in a.tasks.split(","):
            if time.time() - T0 > a.budget_min * 60: print("SKIP", task, seed, flush=True); continue
            one(task, seed)
finally:
    if srv: os.killpg(srv.pid, signal.SIGKILL)
print("DONE", round(time.time() - T0), flush=True)

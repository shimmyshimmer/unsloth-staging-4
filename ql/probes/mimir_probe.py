#!/usr/bin/env python3
"""Probe: the headless coding agent (`mimir run`) against llama-server in small windows, old binary (base) and new binary (head)."""
import argparse, glob, gzip, json, os, re, shutil, signal, socket, subprocess, sys, tempfile, time, urllib.request
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from mimir_proxy import Proxy
from mimir_tasks import make


def server_binary():
    roots = [os.environ.get("LLAMA_ROOT"), os.environ.get("UNSLOTH_STUDIO_HOME"), os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(sys.executable)))), os.path.expanduser("~/.unsloth/studio"), os.path.expanduser("~/.unsloth")]
    for root in roots:
        for p in sorted(glob.glob(os.path.join(root or "/none", "**", "llama-server"), recursive=True)):
            if os.access(p, os.X_OK): return p
    raise SystemExit("FATAL no llama-server found")


def sampling(repo, think):
    try:
        sys.path.insert(0, os.environ["STUDIO_BACKEND"]); from utils.inference import load_inference_config
        c = load_inference_config(repo)
    except Exception as e: print("SAMPLING default", repr(e)[:200]); c = {}
    return {k: c[k] if c.get(k) is not None else v for k, v in dict(temperature=0.7, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0).items()}


def one(binary, px, ctx, task, seed, a, keep, think):
    prompt, files, score = make(task, seed) if not task.startswith("r_") else ("", {}, None); root = Path(tempfile.mkdtemp(prefix="mimir_")); proj, ag = root / "project", root / "agent"; proj.mkdir(); ag.mkdir()
    for f, text in files.items(): (proj / f).parent.mkdir(parents=True, exist_ok=True); (proj / f).write_text(text)
    if score is None:  # the coding and look-up tasks of mtasks.py
        import mtasks; prompt = mtasks.make(task[2:], str(proj), seed); check = mtasks.TASKS[task[2:]][2]
        score = lambda answer, folder: (lambda ok, note: (int(ok), 1, [] if ok else [note[:200]]))(*check(folder, answer))
    model = {"name": "m", "limit": {"context": ctx}, "input": ["text"], "reasoning": True, "reasoningOptions": [{"type": "toggle"}]}
    if a.plain: model = {"name": "m", "limit": {"context": ctx}, "input": ["text"]}
    if a.no_limit: del model["limit"]
    (ag / "settings.json").write_text(json.dumps({"defaultProvider": "local", "defaultModel": "m", "model": {"thinkingEffort": "high" if think else "off"}}))
    (ag / "models.json").write_text(json.dumps({"providers": {"local": {"name": "Local", "baseUrl": f"http://127.0.0.1:{px.port}/v1", "api": "openai-chat-completions", "auth": "none", "models": {"m": model}}}}))
    env = {"HOME": str(root), "PATH": os.environ["PATH"], "MIMIR_CODING_AGENT_DIR": str(ag), "MIMIR_MODELS_PATH": str(ag / "none.json"), "MIMIR_DISABLE_MODELS_FETCH": "1", "NO_PROXY": "127.0.0.1,localhost", "LANG": "C.UTF-8"}
    px.log.clear(); t = time.time(); timeout = False; px.keep = None
    if keep: px.keep = str(keep / f"{a.state}_{ctx}_{task}_{seed}"); os.makedirs(px.keep, exist_ok=True)
    p = subprocess.Popen([binary, "run", "--approve", "--output", "jsonl", prompt], cwd=proj, env=env, stdin=subprocess.DEVNULL, stdout=open(root / "out", "w"), stderr=open(root / "err", "w"), start_new_session=True)
    try: p.wait(a.limit)
    except subprocess.TimeoutExpired: timeout = True; os.killpg(p.pid, signal.SIGTERM); time.sleep(2); p.poll() is None and os.killpg(p.pid, signal.SIGKILL); p.wait()
    secs = time.time() - t; log = list(px.log); main = [r for r in log if r["kind"] == "main"]; summ = [r for r in log if r["kind"] != "main"]; out = (root / "out").read_text(errors="replace"); err = (root / "err").read_text(errors="replace")
    answer = main[-1]["text"] if main else ""; made = "" if task.startswith("r_") else "\n".join(f.read_text(errors="replace")[:20000] for f in sorted(proj.rglob("*")) if f.is_file() and ".mimir" not in f.parts and str(f.relative_to(proj)) not in files); right, n, miss = score(answer + "\n" + made, str(proj)); S = lambda rs, k: sum(r.get(k) or 0 for r in rs)
    calls = [json.dumps(c) for r in main for c in r["calls"]]
    row = dict(ctx=ctx, task=task, seed=seed, think=think, right=right, n=n, miss=miss, secs=round(secs, 1), rc=p.returncode, timeout=timeout, requests=len(main), calls=len(calls), again=len(calls) - len(set(calls)), compactions=out.count('"phase":"Applied"'), skipped=out.count('"phase":"Skipped"'), check_s=round(sum(int(x) for x in re.findall(r'"phase":"(?:Applied|Skipped)"[^{]*?"duration_ms":(\d+)', out)) / 1000, 1), http400=sum(r.get("http") == 400 for r in log), empty=sum(not r["text"].strip() and not r["calls"] for r in main), cut=sum(r["fin"] == "length" for r in main),
               first=(main[0].get("cache") or 0) + (main[0].get("read") or 0) if main else 0, cache=S(main, "cache"), read=S(main, "read"), wrote=S(main, "wrote"), sums=len(summ), sum_read=S(summ, "read"), sum_wrote=S(summ, "wrote"), sum_s=round(S(summ, "s"), 1), inspects=sum('session_id' in c for c in calls), sum_think=S(summ, "think"), sum_over=sum((r.get("s") or 0) >= 29 or "broken" in r for r in summ), sum_texts=[[r["kind"], r["fin"], r["temp"], r["on"], r["think"], r["text"][:400]] for r in summ][:12], sum_empty=sum(not r["text"].strip() for r in summ), sum_cut=sum(r["fin"] == "length" for r in summ), answer=answer[-900:], err=err[-500:], steps=[[r["kind"][0], r.get("http"), r.get("cache"), r.get("read"), r.get("wrote"), r["max_tokens"], r["fin"], [c[0] + " " + c[1][:90] for c in r["calls"]], r.get("s"), r["think"]] for r in log])
    if keep: shutil.copy(root / "out", Path(px.keep) / "out.jsonl"); shutil.copy(root / "err", Path(px.keep) / "err.txt")
    shutil.rmtree(root, ignore_errors=True); return row


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--state", required=True); ap.add_argument("--checkout", type=Path); ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--models", required=True); ap.add_argument("--plan", required=True, help="ctx/ctx:task/task:seeds~..."); ap.add_argument("--think", default="0"); ap.add_argument("--no-limit", action="store_true", help="do not tell the agent the window"); ap.add_argument("--sampling", default=""); ap.add_argument("--head-think", default=""); ap.add_argument("--limit", type=float, default=600); ap.add_argument("--budget-min", type=float, default=90)
    ap.add_argument("--base-bin", default="base"); ap.add_argument("--head-bin", default="head"); ap.add_argument("--plain", action="store_true"); ap.add_argument("--keep", default="")
    a = ap.parse_args(); a.think = a.head_think if a.head_think and a.state == "head" else a.think; t0 = time.time(); a.out = a.out.resolve(); a.out.parent.mkdir(parents=True, exist_ok=True); work = Path(os.environ.get("AMD_CI_WORK", a.out.parent)); rows, setup, rc = [], [], 0
    if a.checkout: os.environ.setdefault("STUDIO_BACKEND", str(a.checkout.resolve() / "studio" / "backend"))
    bins = {}
    for name in (a.base_bin if a.state == "base" else a.head_bin).split("+"):
        binary = bins[name] = str(work / f"mimir_{a.state}_{name}"); open(binary, "wb").write(gzip.open(HERE / f"mimir_{name}.gz").read()); os.chmod(binary, 0o755)
        setup.append("BINARY " + name + " " + subprocess.run(f"sha256sum {binary}; {binary} --version", shell=True, capture_output=True, text=True).stdout.replace("\n", " "))
    srv = server_binary(); setup.append(f"SERVER {srv}"); print(setup, flush=True)
    os.environ.setdefault("HF_HOME", str(work / "hf")); from huggingface_hub import hf_hub_download
    keep = a.out.parent / f"bodies_{a.state}" if a.keep else None; models = a.models.split(",")
    def save(): a.out.write_text(json.dumps(dict(state=a.state, rc=rc, setup=setup, rows=rows), indent=1, ensure_ascii=False), encoding="utf-8")
    for i, spec in enumerate(models):
        repo, file = spec.split(":"); repo = "unsloth/" + repo
        try: path = hf_hub_download(repo, file)
        except Exception as e: rc = 1; setup.append(f"FATAL {spec} {e!r}"[:300]); save(); continue
        smp = json.loads(a.sampling) if a.sampling else sampling(repo, False); setup.append(f"SAMPLING {repo} {smp}")
        for part in a.plan.split("~"):
            ctxs, tasks, seeds = part.split(":")
            for ctx in map(int, ctxs.split("/")):
                with socket.socket() as k: k.bind(("127.0.0.1", 0)); port = k.getsockname()[1]
                slog = work / f"srv_{a.state}.log"
                sp = subprocess.Popen([srv, "-m", path, "-c", str(ctx), "-np", "1", "-ngl", "99", "--jinja", "--port", str(port), "--host", "127.0.0.1", "--no-context-shift", "--temp", str(smp["temperature"]), "--top-p", str(smp["top_p"]), "--top-k", str(smp["top_k"]), "--min-p", str(smp["min_p"]), "--presence-penalty", str(smp["presence_penalty"]), "--seed", "7"], stdout=open(slog, "w"), stderr=subprocess.STDOUT, env=dict(os.environ, LD_LIBRARY_PATH=os.path.dirname(srv) + ":" + os.environ.get("LD_LIBRARY_PATH", "")))
                for _ in range(600):
                    try: urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2); break
                    except Exception: time.sleep(0.5)
                    if sp.poll() is not None: break
                if sp.poll() is not None: rc = 1; setup.append(f"FATAL server {spec} {ctx} " + slog.read_text(errors="replace")[-400:]); save(); continue
                px = Proxy(port, studio=not a.plain)
                for seed in map(int, seeds.split(",")):
                    for task in tasks.split("/"):
                        for think, arm in [(t, b) for t in a.think.split(",") for b in bins]:
                            if time.time() - t0 > a.budget_min * 60: setup.append(f"BUDGET {file} {ctx} {task} {seed} {arm}"); continue
                            row = dict(model=file, arm=arm, **one(bins[arm], px, ctx, task, seed, a, keep and keep / arm if seed == int(seeds.split(",")[0]) else None, think == "1")); rows.append(row); save()
                            print({k: v for k, v in row.items() if k not in ("steps", "answer", "sum_texts")}, flush=True)
                sp.terminate(); sp.wait(30); px.srv.shutdown()
    save(); print("DONE", len(rows), "rows", round(time.time() - t0), "s", flush=True); return 0


if __name__ == "__main__": sys.exit(main())

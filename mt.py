# SPDX-License-Identifier: AGPL-3.0-only
"""mt.py OLD NEW : public macOS arm64 packages on this Mac: both start on Metal, NEW with and without GGML_METAL_FA_SPARSE_TENSOR=1, the same replies in all of them, no shader error. Prints RESULT METAL START PASS / FAIL"""
import hashlib, json, os, platform, re, subprocess as sp, sys, tarfile, time, urllib.request as ur
OLD, NEW = sys.argv[1:3]; W = os.path.abspath("w"); os.makedirs(W, exist_ok=True); U = "https://github.com/unslothai/llama.cpp/releases/download/"; bad = []; PORT = 18333
print("macOS", platform.mac_ver()[0], platform.machine(), sp.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip(), flush=True)
def get(u, f):
    for i in range(6):
        try: ur.urlretrieve(u, f); return f
        except OSError as e: print("again", e); time.sleep(10 * (i + 1))
    sys.exit("DOWNLOAD FAILED " + u)
def pkg(t):
    s = json.load(open(get(U + t + "/llama-prebuilt-sha256.json", W + "/" + t + ".json")))["artifacts"]; n = next(x for x in s if "macos-arm64" in x and x.endswith(".tar.gz")); f = get(U + t + "/" + n, W + "/" + n); assert hashlib.sha256(open(f, "rb").read()).hexdigest() == s[n]["sha256"], n
    d = W + "/" + t; tarfile.open(f).extractall(d, filter="data"); return next(os.path.join(a, "llama-server") for a, _, c in os.walk(d) if "llama-server" in c)
B = {"old": pkg(OLD), "new": pkg(NEW)}; M = get("https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_K_M.gguf", W + "/q.gguf"); assert hashlib.sha256(open(M, "rb").read()).hexdigest() == "ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a"
TINY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "q4tiny.gguf"); LONG = " ".join("Line %d: the ferry to island %d leaves at %d and carries %d people." % (i, i * 7 % 41, i * 13 % 24, i * 31 % 97) for i in range(260))
ASK = {"q": [("What is the capital of France? Answer in one sentence.", 48), ("Write a short poem about the sea.", 96), (LONG + "\n\nTo which island does the ferry of line 7 go?", 64)], "tiny": [("one two three", 32), (LONG, 32), (LONG[3000:], 32)]}
def run(name, b, m, extra, env):
    lf = "%s/%s.log" % (W, name); e = {k: v for k, v in os.environ.items() if not k.startswith(("GGML_", "LLAMA_"))}; e.update(env); f = open(lf, "w"); p = sp.Popen([b, "-m", m, "-ngl", "99", "-c", "16384", "--parallel", "1", "--host", "127.0.0.1", "--port", str(PORT), "--verbosity", "4", *extra], stdout=f, stderr=sp.STDOUT, env=e); out = []; t0 = time.time()
    try:
        while True:
            if p.poll() is not None: raise RuntimeError("ended with %s" % p.returncode)
            try:
                if json.load(ur.urlopen("http://127.0.0.1:%d/health" % PORT, timeout=3)).get("status") == "ok": break
            except OSError: time.sleep(0.5)
            if time.time() - t0 > 400: raise RuntimeError("no start")
        s = time.time() - t0
        for c, n in ASK["tiny" if m == TINY else "q"]: r = json.load(ur.urlopen(ur.Request("http://127.0.0.1:%d/completion" % PORT, json.dumps(dict(prompt=c, n_predict=n, temperature=0, seed=1, cache_prompt=False, ignore_eos=True, return_tokens=True)).encode(), {"Content-Type": "application/json"}), timeout=900)); out.append(r["tokens"])
        print(name, "started in %.1f s," % s, len(out), "answers,", r["timings"]["prompt_n"], "tokens in the last prompt", flush=True)
    except Exception as x: bad.append("%s: %r" % (name, x)); print("ERROR", name, repr(x), flush=True)
    p.terminate(); p.wait(60); f.close(); t = open(lf, errors="replace").read()
    for x in re.findall(r"(?im)^.*(?:has tensor|GPU name|GPU family|has bfloat).*$", t)[:6] if name == "new_q" else []: print("   ", x[:160])
    if re.search(r"error compiling source|failed to (?:create|compile|load).{0,40}(?:library|pipeline)", t): bad.append(name + ": shader error"); print("\n".join(re.findall(r"(?m)^.*(?:error compiling|failed to).*$", t)[:6]))
    if not re.search(r"offloaded \d+/\d+ layers to GPU", t) or "MTL0" not in t and "Metal" not in t: bad.append(name + ": not on Metal")
    if "the sparse attention path uses the matrix units" in t: bad.append(name + ": uses the matrix units"); print("USES THE MATRIX UNITS", name)
    if bad and not out: print(t[-3000:])
    return out
SW = {"GGML_METAL_FA_SPARSE_TENSOR": "1"}; TX = ["--override-kv", "qwen4exp.context_length=int:65536"]; R = {n: run(n, *a) for n, a in {"old_q": (B["old"], M, [], {}), "new_q": (B["new"], M, [], {}), "new_q_on": (B["new"], M, [], SW), "old_tiny": (B["old"], TINY, TX, {}), "new_tiny": (B["new"], TINY, TX, {}), "new_tiny_on": (B["new"], TINY, TX, SW)}.items()}
for k in ("q", "tiny"):
    for n in ("new_" + k, "new_" + k + "_on"):
        same = sum(a == b for a, b in zip(R["old_" + k], R[n])); print(n, "same replies as the release before:", same, "of 3"); same == 3 or bad.append("%s: %d of 3 replies" % (n, same))
print("RESULT METAL START", "PASS" if not bad else "FAIL " + " | ".join(bad)); sys.exit(bool(bad))

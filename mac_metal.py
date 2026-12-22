"""Pinned fork on Metal, base (b8ee94ca) against base + PRs 136 + 137, and the shipped zip. usage: mac_metal.py BINS_DIR MODELS_DIR OUT"""
import hashlib, json, os, re, subprocess, sys, time
from pathlib import Path

import numpy as np
from PIL import Image

B, MD, O = map(Path, sys.argv[1:4]); O.mkdir(parents=True, exist_ok=True); SMOKE = os.environ.get("SMOKE") == "1"
P = "a red fox sitting in fresh snow at dawn, detailed fur, soft golden light, 35mm photo"
KS = {"SD_METAL_IM2COL_DISABLE": "1", "SD_METAL_COPY_DISABLE": "1", "GGML_METAL_FUSION_DISABLE": "1"}
JOBS = {"klein4b": dict(dit="klein4b_nobf16.gguf", llm="Qwen3-4B-Q4_K_M.gguf", vae="flux2-vae.safetensors", px=128 if SMOKE else 512, steps=1 if SMOKE else 4),
        "h3img4": dict(dit="h3_4blocks.gguf", llm="h3te_2layers.gguf", vae="h3_vae.safetensors", px=256, steps=6)}


def run(job, arm, tag, env=None, extra=()):
    j = JOBS[job]; out = O / f"{job}_{tag}.png"
    exe = next((B / arm).rglob("sd-cli"))
    cmd = [str(exe), "--mode", "img_gen", "--diffusion-model", str(MD / j["dit"]), "--llm", str(MD / j["llm"]), "--vae", str(MD / j["vae"]), "-p", P, "--steps", str(j["steps"]),
           "-W", str(j["px"]), "-H", str(j["px"]), "-s", "42", "--sampling-method", "euler", "--cfg-scale", "1", "--diffusion-fa", "--rng", "cpu", "--mmap", "-o", str(out), "-v", *extra]
    t = time.time()
    try: p = subprocess.run(["/usr/bin/time", "-l", *cmd], capture_output=True, text=True, errors="replace", env={**os.environ, **(env or {})}, timeout=2700); txt, rc = p.stdout + p.stderr, p.returncode
    except subprocess.TimeoutExpired as e: txt, rc = str(e), "timeout"
    (O / f"log_{job}_{tag}.txt").write_text(" ".join(cmd) + "\n" + txt[-90000:])
    g = lambda pat: (m := re.findall(pat, txt)) and float(m[-1]) or None  # noqa: E731
    r = dict(job=job, arm=arm, tag=tag, rc=rc, wall_s=round(time.time() - t, 1), sampling_s=g(r"sampling completed, taking ([\d.]+)s"), decode_s=g(r"decode_first_stage completed, taking ([\d.]+)s"),
             footprint_gib=(lambda v: v and round(v / 2**30, 2))(g(r"(\d+)\s+peak memory footprint")), kernels={k: int(v) for k, v in re.findall(r"CI_KERNEL (\w+) (\d+)", txt)},
             metal=bool(re.search(r"MTL0|ggml_metal", txt)), png=None)
    if out.exists():
        a = np.asarray(Image.open(out).convert("RGB")); r.update(png=hashlib.sha256(a.tobytes()).hexdigest()[:12], std=round(float(a.std()), 1))
    if rc != 0: r["tail"] = txt[-1200:]
    print("RUN", json.dumps(r), flush=True); open(O / "results.jsonl", "a").write(json.dumps(r) + "\n"); return r


def cmp(job, a, b):
    f = [O / f"{job}_{t}.png" for t in (a, b)]
    if not all(x.exists() for x in f): return None
    x, y = (np.asarray(Image.open(q).convert("RGB"), dtype=np.float64) for q in f); m = ((x - y) ** 2).mean()
    return dict(identical=bool(m == 0), psnr=99.0 if m == 0 else round(float(10 * np.log10(255**2 / m)), 2), max_abs=int(abs(x - y).max()))


bad = 0
for job in (["klein4b"] if SMOKE else os.environ.get("JOBS", "klein4b h3img4").split()):
    if SMOKE: R = [run(job, "shipped", "S0"), run(job, "shipped", "S1")]
    else:
        R = ([run(job, "shipped", "S0")] if job != "h3img4" else []) + [run(job, *x) for x in (("base", "base0"), ("head", "head0"), ("head", "head1"), ("base", "base1"))]
        R += [run(job, "head", "head_off", KS), run(job, "head", "head_ropeonly", {k: v for k, v in KS.items() if "SD_" in k}), run(job, "head", "head_copyonly", {"GGML_METAL_FUSION_DISABLE": "1"}),
              run(job, "base", "basecpu", extra=("--backend", "diffusion=cpu"))]
        s = {f"{a}|{b}": cmp(job, a, b) for a, b in (("S0", "base0"), ("base0", "base1"), ("head0", "head1"), ("base0", "head0"), ("base0", "head_off"), ("base0", "head_ropeonly"), ("base0", "head_copyonly"), ("base0", "basecpu"), ("head0", "basecpu"))}
        print("COMPARE", job, json.dumps(s, indent=1), flush=True); (O / f"compare_{job}.json").write_text(json.dumps(s, indent=1))
        h = next(r for r in R if r["tag"] == "head0"); bad += int(not (h["kernels"].get("copy") or h["kernels"].get("im2col"))) + int(not any(k.startswith("rope") for k in h["kernels"]))
    bad += sum(r["rc"] != 0 or not r["metal"] or not r["png"] for r in R)
if "h3img4" in os.environ.get("JOBS", "") and (O / "h3img4_base0.png").exists():   # PR 143 path: the H3 VAE encodes one picture (img2img); reported, not fatal
    JOBS["h3i2i"] = JOBS["h3img4"]; ini = ("-i", str(O / "h3img4_base0.png"), "--strength", "0.7")
    for x in (("base", "base0", None), ("head", "head0", None), ("head", "head_off", KS), ("head", "head_136only", {"GGML_METAL_FUSION_DISABLE": "1"}), ("base", "base_3dconv", {"SD_VAE_FRAME_COLLAPSE": "0"})): run("h3i2i", x[0], x[1], x[2], ini)
    print("COMPARE h3i2i", json.dumps({f"{a}|{b}": cmp("h3i2i", a, b) for a, b in (("base0", "head0"), ("base0", "head_off"), ("base0", "head_136only"), ("head0", "head_136only"), ("base0", "base_3dconv"))}, indent=1), flush=True)
print("DONE bad =", bad); sys.exit(1 if bad else 0)

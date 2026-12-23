"""Images and Video model lists with /api/system faked as a 16 GB card and an RTX 4090. usage: shots.py URL HOME SRC LABEL OUT"""

import json, os, re, subprocess, sys, urllib.request
from pathlib import Path
from playwright.sync_api import sync_playwright

url, home, src, label, out = (
    sys.argv[1],
    Path(sys.argv[2]),
    Path(sys.argv[3]),
    sys.argv[4],
    Path(sys.argv[5]),
)
out.mkdir(parents = True, exist_ok = True)


def post(
    path,
    body,
    tok = None,
):
    h = {"Content-Type": "application/json", **({"Authorization": "Bearer " + tok} if tok else {})}
    return json.loads(
        urllib.request.urlopen(
            urllib.request.Request(url + path, json.dumps(body).encode(), h, method = "POST"),
            timeout = 120,
        ).read()
    )


boot = (home / "auth/.bootstrap_password").read_text().strip()
t = post("/api/auth/login", {"username": "unsloth", "password": boot})
t = post(
    "/api/auth/change-password",
    {"current_password": boot, "new_password": "Shots-" + os.urandom(9).hex()},
    t["access_token"],
)
# This side's own rows, as its backend publishes them on such a PC (Studio's own Python).
READ = """
import ast, json, sys
text = open("main.py").read(); chip = sys.argv[1]
fn = next(n for n in ast.walk(ast.parse(text)) if isinstance(n, ast.FunctionDef) and n.name == "_diffusers_offload_tiers")
from utils.hardware import hardware, amd
import core.inference.video_minimax_h3 as h3
h3.h3_host_total_bytes = lambda: int(float(sys.argv[2]) * 2**30)
if chip: hardware.IS_ROCM = True; amd.amd_kfd_gpu_gfx_targets = lambda: [chip]
ns = {"_nvidia_backend": lambda: not chip}; exec(ast.get_source_segment(text, fn), ns); print("ROWS" + json.dumps(ns["_diffusers_offload_tiers"]()))
"""


def rows(chip, total):
    r = subprocess.run(
        [str(home / "unsloth_studio/bin/python"), "-c", READ, chip, str(total)],
        cwd = src / "studio/backend",
        env = {**os.environ, "PYTHONPATH": str(src / "studio/backend")},
        capture_output = True,
        text = True,
    )
    line = [x for x in r.stdout.splitlines() if x.startswith("ROWS")]
    if not line:
        sys.exit(r.stderr[-2000:])
    return json.loads(line[-1][4:])


CARDS = {
    "rtx4060ti16_32gb": ("NVIDIA GeForce RTX 4060 Ti", 16.0, 27.4, 31.2, ""),
    "rtx4090_64gb": ("NVIDIA GeForce RTX 4090", 23.99, 54.2, 62.6, ""),
    "rx9060xt16_32gb": ("AMD Radeon RX 9060 XT", 15.92, 27.4, 31.2, "gfx1200"),
}
seed = "(()=>{const s=%s;for(const k in s)localStorage.setItem(k,s[k]);})();" % json.dumps(
    {
        "unsloth_auth_token": t["access_token"],
        "unsloth_auth_refresh_token": t.get("refresh_token", ""),
    }
)
bad = 0
with sync_playwright() as p:
    b = p.chromium.launch()
    for key, (name, card, free, total, chip) in CARDS.items():
        ROWS = rows(chip, total)
        print("RESULT", label, key, "rows", json.dumps(ROWS))
        back = "rocm" if chip else "cuda"

        def fake(route):
            r = route.fetch()
            try:
                j = r.json()
            except Exception:
                return route.fulfill(response = r)
            if isinstance(j, dict) and "gpu" in j:
                d = {
                    "index": 0,
                    "visible_ordinal": 0,
                    "name": name,
                    "memory_total_gb": card,
                    "vram_used_gb": 0.6,
                    "vram_free_gb": round(card - 0.6, 2),
                }
                g = {**(j.get("gpu") or {}), "available": True, "backend": back, "devices": [d]}
                j.update(
                    gpu = g,
                    inference_gpu = g,
                    device_backend = back,
                    dense_quant_supported = not chip,
                    dense_quant_schemes = [] if chip else ["int8", "fp8"],
                    quantised_streaming = not chip,
                    video_supported = True,
                    video_unsupported_reason = None,
                    video_unsupported_message = None,
                    video_cpu_experimental = False,
                    diffusers_offload_tiers = ROWS,
                )
                j["memory"] = {**j["memory"], "available_gb": free, "total_gb": total}
            route.fulfill(response = r, json = j)

        for page_name, tour, want in (
            ("images", "image", "MiniMax-H3-Image"),
            ("video", "video", "LTX"),
        ):
            c = b.new_context(viewport = {"width": 1500, "height": 1100})
            c.add_init_script(seed)
            pg = c.new_page()

            def video(
                route,
            ):  # the runner has no GPU: every reply that carries the video verdict says yes
                r = route.fetch()
                try:
                    j = r.json()
                except Exception:
                    return route.fulfill(response = r)
                if isinstance(j, dict) and "video_supported" in j:
                    j.update(
                        video_supported = True,
                        video_unsupported_reason = None,
                        video_unsupported_message = None,
                    )
                route.fulfill(response = r, json = j)

            pg.route(re.compile(r".*/api/(health|system/hardware|system/[a-z_]+)(\?.*)?$"), video)
            pg.route(re.compile(r".*/api/system(\?.*)?$"), fake)
            pg.goto(f"{url}/{page_name}", wait_until = "domcontentloaded")
            pg.wait_for_timeout(9000)
            tr = pg.locator(f"[data-tour='{tour}-model']").first
            if not tr.count():
                tr = pg.locator("button").filter(has_text = re.compile(r"Select .*model", re.I)).first
            opts = pg.locator("[data-model-picker-option]")
            for i in range(6):
                try:
                    tr.click(timeout = 20000)
                    opts.first.wait_for(state = "visible", timeout = 8000)
                    break
                except Exception:
                    if i == 5:
                        pg.screenshot(path = str(out / f"{label}_{key}_{page_name}_FAILED.png"))
                        print(pg.inner_text("body")[:800])
                        raise
                    pg.keyboard.press("Escape")
                    pg.wait_for_timeout(800)
            pg.wait_for_timeout(5000)
            seen = 0
            for i in range(min(opts.count(), 14)):
                o = opts.nth(i)
                txt = re.sub(r"\s*\n\s*", " | ", o.inner_text().strip())
                dim = o.evaluate(
                    "e=>{let m=1;for(const n of [e,...e.querySelectorAll('*')])m=Math.min(m,+getComputedStyle(n).opacity||1);return m}"
                )
                print(
                    "RESULT",
                    label,
                    key,
                    page_name,
                    "row",
                    i,
                    "dim" if dim < 0.9 else "full",
                    dim,
                    txt[:120],
                )
                seen += want in txt
            bad += not seen
            menu = pg.locator(".unsloth-model-selector-menu").first
            row = opts.filter(has_text = want).first
            row.scroll_into_view_if_needed()
            menu.screenshot(
                path = str(out / f"{label}_{key}_{page_name}.png")
            ) if menu.count() else pg.screenshot(path = str(out / f"{label}_{key}_{page_name}.png"))
            try:
                row.get_by_text(re.compile(want)).first.hover()
                pg.wait_for_timeout(1800)
                print(
                    "RESULT",
                    label,
                    key,
                    page_name,
                    "tooltip",
                    re.sub(
                        r"\s+",
                        " ",
                        " / ".join(pg.locator('[data-slot="tooltip-content"]').all_inner_texts()),
                    )[:300],
                )
                pg.screenshot(
                    path = str(out / f"{label}_{key}_{page_name}_hover.png"),
                    clip = {"x": 290, "y": 5, "width": 820, "height": 485},
                )
            except Exception as e:
                print("RESULT", label, key, page_name, "tooltip failed", str(e)[:150])
            c.close()
    b.close()
sys.exit(1 if bad else 0)

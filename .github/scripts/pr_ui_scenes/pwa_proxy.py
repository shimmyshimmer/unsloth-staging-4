import asyncio
import base64
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from threading import Thread
from urllib.parse import urlsplit
from PIL import Image
import httpx
from playwright.async_api import async_playwright


async def devtools(browser):
    c = await browser.new_browser_cdp_session()
    async with asyncio.timeout(15):
        while True:
            ts = (await c.send("Target.getTargets"))["targetInfos"]
            dt = next((t for t in ts if t["url"].startswith("devtools://")), None)
            if dt:
                break
            await asyncio.sleep(0.15)
    sid = (await c.send("Target.attachToTarget", {"targetId": dt["targetId"], "flatten": False}))[
        "sessionId"
    ]
    replies = asyncio.Queue()
    c.on(
        "Target.receivedMessageFromTarget",
        lambda ev: replies.put_nowait(json.loads(ev["message"])),
    )
    idx = 0

    async def call(method, **params):
        nonlocal idx
        idx += 1
        await c.send(
            "Target.sendMessageToTarget",
            {
                "sessionId": sid,
                "message": json.dumps(dict(id = idx, method = method, params = params)),
            },
        )
        async with asyncio.timeout(12):
            while True:
                msg = await replies.get()
                if msg.get("id") == idx:
                    if "error" in msg:
                        raise RuntimeError(msg["error"])
                    return msg["result"]

    async def js(x):
        r = await call("Runtime.evaluate", expression = x, returnByValue = True, awaitPromise = True)
        if "exceptionDetails" in r:
            raise RuntimeError(r["exceptionDetails"]["text"], r["result"].get("description"))
        return r["result"].get("value")

    return call, js


async def drive(session, out_dir, label, **kwargs):
    seen = []
    with httpx.Client(base_url = session.base_url, trust_env = False) as upstream:

        class Proxy(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                path = urlsplit(self.path).path
                if path == "/sign-in":
                    self.send_response(302)
                    self.send_header("Set-Cookie", "signed_in=yes; HttpOnly; SameSite=Lax; Path=/")
                    self.send_header("Location", "/")
                    self.end_headers()
                    return
                if path == "/login":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html")
                    self.end_headers()
                    self.wfile.write(b"<!doctype html><title>Sign in</title>")
                    return
                signed = "signed_in=yes" in self.headers.get("Cookie", "")
                if path == "/manifest.webmanifest":
                    seen.append(signed)
                if not signed:
                    self.send_response(302)
                    self.send_header("Location", "/login")
                    self.end_headers()
                    return
                if path.startswith(("/api/", "/v1/", "//")) or not self.path.startswith("/"):
                    self.send_error(404)
                    return
                r = upstream.get(self.path)
                self.send_response(r.status_code)
                self.send_header("Content-Type", r.headers.get("content-type", "text/plain"))
                self.send_header("Content-Length", str(len(r.content)))
                self.end_headers()
                self.wfile.write(r.content)

        with ThreadingHTTPServer(("127.0.0.1", 0), Proxy) as srv:
            t = Thread(target = srv.serve_forever, daemon = True)
            t.start()
            try:
                async with async_playwright() as p:
                    b = await p.chromium.launch_persistent_context(
                        user_data_dir = "",
                        viewport = {"width": 1280, "height": 900},
                        channel = "chromium",
                        args = ["--disable-gpu", "--auto-open-devtools-for-tabs"],
                    )
                    try:
                        page = b.pages[0]
                        await page.goto(
                            f"http://127.0.0.1:{srv.server_port}/sign-in",
                            wait_until = "domcontentloaded",
                        )
                        c = await page.context.new_cdp_session(page)
                        result = await c.send("Page.getAppManifest")
                        cross = await page.locator('link[rel="manifest"]').get_attribute(
                            "crossorigin"
                        )
                        count = await page.locator("[crossorigin]").count()
                        errors = [e["message"] for e in result["errors"]]
                        doc = json.loads(result["data"]) if not errors else {}
                        facts = dict(
                            cookie = seen[0] if seen else None,
                            errors = errors,
                            name = doc.get("name"),
                            display = doc.get("display"),
                            crossorigin = cross,
                            count = count,
                        )
                        print(label, facts, flush = True)
                        if label == "BEFORE":
                            assert (
                                seen
                                and not any(seen)
                                and any("syntax" in e.lower() for e in errors)
                                and not cross
                                and count == 0
                            )
                        else:
                            assert (
                                seen
                                and all(seen)
                                and not errors
                                and doc["name"] == "Unsloth"
                                and doc["display"] == "standalone"
                                and cross == "use-credentials"
                                and count == 1
                            )
                        call, js = await devtools(b.browser)
                        async with asyncio.timeout(20):
                            while not await js("!!document.querySelector('.root-view')"):
                                await asyncio.sleep(0.1)
                            await js(
                                "import('./ui/legacy/legacy.js').then(m=>m.ViewManager.ViewManager.instance().showView('resources'))"
                            )
                            while not await js("""(() => {
                               const text = r=>[r.textContent||'', ...[...r.querySelectorAll('*')].filter(e=>e.shadowRoot).map(e=>text(e.shadowRoot))].join(' ');
                               return /Syntax error|standalone/i.test(text(document.body))
                            })()"""):
                                await asyncio.sleep(0.2)
                        data = await call("Page.captureScreenshot")
                        im = Image.open(BytesIO(base64.b64decode(data["data"])))
                        shot = out_dir / "manifest.png"
                        im.crop((im.width - 554, 0, im.width, min(740, im.height))).save(shot)
                        return [shot], facts
                    finally:
                        await b.close()
            finally:
                srv.shutdown()
                t.join()

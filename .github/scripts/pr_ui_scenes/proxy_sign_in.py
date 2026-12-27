"""Real login page; the two auth requests go through a local test proxy."""

import os
import secrets
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx

from playwright.async_api import async_playwright
from studio_test_kit.accounts import list_accounts, onboard_account


@contextmanager
def local_proxy(base, engine):
    proof = os.environ["UNSLOTH_STUDIO_TRUSTED_PROXY_SECRET"]
    with httpx.Client(base_url = base, trust_env = False, timeout = 30) as upstream:

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def handle_request(self):
                if not self.path.startswith("/") or self.path.startswith("//"):
                    return self.send_error(400)
                headers = {
                    k.lower(): v
                    for k, v in self.headers.items()
                    if k.lower() not in ("host", "connection", "accept-encoding", "content-length")
                }
                headers.update(
                    {"x-forwarded-host": "studio.example.com", "accept-encoding": "identity"}
                )
                if self.path in ("/api/auth/status", "/api/auth/proxy-login"):
                    print(
                        engine,
                        self.command,
                        "fetch site",
                        headers.get("sec-fetch-site"),
                        flush = True,
                    )
                    headers.update({"remote-user": "alice", "x-unsloth-proxy-secret": proof})
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                response = upstream.request(
                    self.command, base + self.path, headers = headers, content = body
                )
                self.send_response(response.status_code)
                for k, v in response.headers.items():
                    if k.lower() not in (
                        "content-encoding",
                        "content-length",
                        "connection",
                        "transfer-encoding",
                    ):
                        self.send_header(k, v)
                self.send_header("Content-Length", str(len(response.content)))
                self.end_headers()
                try:
                    self.wfile.write(response.content)
                except (ConnectionResetError, BrokenPipeError):
                    pass

            do_GET = do_POST = handle_request

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as srv:
            t = threading.Thread(target = srv.serve_forever, daemon = True)
            t.start()
            try:
                yield f"http://127.0.0.1:{srv.server_port}"
            finally:
                srv.shutdown()
                t.join()


async def drive(session, out_dir, label, **kwargs):
    base = session.base_url
    if not any(a["username"] == "alice" for a in await list_accounts(base, session.access_token)):
        await onboard_account(base, session.access_token, "alice", secrets.token_urlsafe(32))
    after = label == "AFTER"
    shot = out_dir / "login.png"
    facts = {}
    async with async_playwright() as pw:
        for engine in os.getenv("PR20035_BROWSERS", "chromium").split(","):
            browser = (
                await pw.chromium.launch(channel = "msedge", headless = True)
                if engine == "msedge"
                else await getattr(pw, engine).launch(headless = True)
            )
            try:
                context = await browser.new_context(
                    viewport = {"width": 720, "height": 800},
                    locale = "en-US",
                    record_video_dir = out_dir / "video" if engine == "chromium" else None,
                )
                page = await context.new_page()
                proxy = local_proxy(base, engine)
                url = proxy.__enter__()
                async with page.expect_response(f"{url}/api/auth/status") as result:
                    await page.goto(url + "/login")
                status = await (await result.value).json()
                assert status["login_mode"] == "multi" and status.get("proxy_username") == (
                    "alice" if after else None
                )
                await page.locator("#username").wait_for()
                await page.locator("input[type=password]").first.wait_for()
                button = page.get_by_role("button", name = "Continue as alice", exact = True)
                if after:
                    await button.wait_for()
                assert await button.count() == int(after)
                await page.evaluate("document.fonts.ready")
                await page.screenshot(
                    path = shot if engine == "chromium" else out_dir / f"{engine}.png",
                    animations = "disabled",
                    clip = {"x": 105, "y": 60, "width": 510, "height": 680},
                )
                facts[engine] = {"password_form": True, "offer": await button.count()}
                if after:
                    async with page.expect_response(f"{url}/api/auth/proxy-login") as login:
                        await button.click()
                    assert (await login.value).status == 200
                    await page.wait_for_url("**/chat**")
                    facts[engine]["signed_in"] = True
                await context.close()
            finally:
                await browser.close()
                proxy.__exit__(None, None, None)
    return [shot], facts

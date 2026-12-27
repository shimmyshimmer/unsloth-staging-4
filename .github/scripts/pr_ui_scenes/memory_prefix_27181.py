import asyncio
import json
import os
import re
import threading
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def measure(session):
    from pr_ui_scenes._common import api_get, api_post
    from pr_ui_scenes.chat_export_filename import _put

    key = "/api/settings/learned-memory"
    thread = "prefix-" + uuid.uuid4().hex[:10]
    for name in (thread, thread + "-b"):
        api_post(
            session,
            "/api/chat/threads",
            dict(
                id = name,
                title = "Document review",
                modelType = "base",
                modelId = "test",
                createdAt = 1798300000000,
            ),
        )

    def save(**changes):
        before = api_get(session, key)
        return _put(session, key, dict(revision = before["revision"], **changes))

    save(enabled = True, clear = True)
    first = "You prefer short replies."
    second = "You use metric units."
    save(key = "style", value = first)
    sent = []

    class Provider(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            sent.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(
                b'data: {"choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'
            )

    with ThreadingHTTPServer(("127.0.0.1", 0), Provider) as server:
        worker = threading.Thread(target = server.serve_forever, daemon = True)
        worker.start()
        try:

            def ask():
                payload = dict(
                    model = "test",
                    provider_type = "custom",
                    stream = True,
                    provider_base_url = f"http://127.0.0.1:{server.server_port}/v1",
                    thread_id = thread,
                    context_window = 262144,
                    messages = [
                        dict(role = "system", content = "You are helpful."),
                        dict(
                            role = "user", content = "Read this document. " + "A long chapter. " * 12000
                        ),
                    ],
                )
                req = urllib.request.Request(
                    session.base_url + "/api/inference/chat/completions",
                    data = json.dumps(payload).encode(),
                    headers = {
                        "Content-Type": "application/json",
                        "Authorization": "Bearer " + session.access_token,
                    },
                )
                with urllib.request.urlopen(req, timeout = 120) as res:
                    body = res.read()
                    assert b"ok" in body, body[:100]
                assert first in sent[-1]["messages"][0]["content"]
                return json.dumps(sent[-1]["messages"], separators = (",", ":")).encode()

            a = ask()
            b = ask()
            assert a == b
            save(key = "units", value = second)
            c = ask()
            print(
                "Provider: repeat identical; bytes before/after",
                len(a),
                len(c),
                "common prefix",
                len(os.path.commonprefix([a, c])),
                flush = True,
            )
        finally:
            server.shutdown()
            worker.join()
    for i, (role, word) in enumerate(
        [("user", "Review this chapter."), ("assistant", "The chapter is ready for review.")]
    ):
        mid = thread + str(i)
        _put(
            session,
            f"/api/chat/threads/{thread}/messages/{mid}",
            dict(
                id = mid,
                threadId = thread,
                parentId = thread + "0" if i else None,
                role = role,
                content = [dict(type = "text", text = word)],
                createdAt = 1798300000001 + i,
            ),
        )
    preview = api_get(
        session, "/api/chat/memory-context?thread_id=" + thread + "&context_length=4096"
    )
    values = [fact["value"] for fact in preview["facts"]]
    assert first in values and (second in values) == (a != c)
    return (
        thread,
        values,
        dict(prefix_bytes = len(os.path.commonprefix([a, c])), same = a == c, preview = values),
    )


async def drive(session, out_dir, label, **kwargs):
    from studio_test_kit.auth import seed_init_script
    from studio_test_kit.ui import open_chat

    thread, values, facts = await asyncio.to_thread(measure, session)
    assert facts["same"] == (label.upper() == "AFTER"), facts
    path = out_dir / f"{label.lower()}_memory.png"
    async with open_chat(
        session.base_url,
        init_scripts = [seed_init_script(session, [])],
        viewport = (1440, 900),
        headless = True,
    ) as sp:
        page = sp.page
        await page.goto(session.base_url + "/chat?thread=" + thread, wait_until = "domcontentloaded")
        try:
            await page.get_by_text("The chapter is ready for review.").first.wait_for(timeout = 45000)
            await page.get_by_role(
                "button", name = re.compile(r"(context (usage|window)|token usage):", re.I)
            ).first.click(timeout = 20000)
            panel = page.get_by_role("dialog", name = "Context", exact = True)
            await (
                panel.locator("summary").filter(has_text = "Memory in this chat").click(timeout = 15000)
            )
            for value in values:
                await panel.get_by_text(value, exact = True).wait_for(timeout = 15000)
            toggle = panel.get_by_role("switch", name = "Memory in this chat")
            await toggle.wait_for(state = "visible", timeout = 15000)
            assert await toggle.is_checked()
            await page.evaluate("document.fonts.ready")
            assert await panel.locator("li p[title]").count() == len(values)
            await panel.screenshot(path = str(path), animations = "disabled")
            from PIL import Image

            with Image.open(path) as frame:
                canvas = Image.new("RGB", (360, 315), "white")
                canvas.paste(frame, ((360 - frame.width) // 2, 12))
                canvas.save(path)
        except Exception:
            await page.screenshot(path = str(out_dir / f"{label.lower()}_diagnostic.png"))
            raise
    return [path], facts

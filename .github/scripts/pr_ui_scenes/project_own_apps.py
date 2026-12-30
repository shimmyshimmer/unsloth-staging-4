"""Scene: which MCP tools the model receives in a regular chat and in two projects with their own apps.

Three local MCP servers are on in Settings; MCP starts off, as in a fresh install. Project "Tickets" picks
one server, project "Coding" the other two. A message is sent from a new chat in each place through a
scripted OpenAI-compatible endpoint that records the tools Studio sent it. No model, no GPU, no network.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

WORKSPACE = Path(
    os.environ.get("WORKSPACE")
    or os.environ.get("UNSLOTH_WORKSPACE")
    or Path(__file__).resolve().parents[2]
)
sys.path.insert(0, str(WORKSPACE))
sys.path.insert(0, str(WORKSPACE / "scripts"))

from pr_ui_scenes._common import Session, api_delete, api_get, api_post  # noqa: E402
from studio_test_kit.auth import seed_init_script  # noqa: E402
from studio_test_kit.ui import open_chat  # noqa: E402

SERVERS = {"Ticket desk": "list_tickets", "Code host": "list_issues", "Docs search": "search_docs"}
PROJECTS = {"Tickets": ["Ticket desk"], "Coding": ["Code host", "Docs search"]}
PROVIDER, MODEL = "Apps Scene", "apps-model"


class _Quiet(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        pass

    def body(self):
        return json.loads(self.rfile.read(int(self.headers.get("content-length") or 0)) or b"{}")

    def reply(
        self,
        data: bytes,
        kind = "application/json",
        status = 200,
    ):
        self.send_response(status)
        self.send_header("content-type", kind)
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def _serve(handler):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target = server.serve_forever, daemon = True).start()
    return server


def _mcp(tool: str):
    class Handler(_Quiet):
        def do_GET(self):
            self.reply(b"", status = 405)

        def do_DELETE(self):
            self.reply(b"", status = 200)

        def do_POST(self):
            msg = self.body()
            if "id" not in msg:
                return self.reply(b"", status = 202)
            method = msg.get("method")
            if method == "initialize":
                result = {
                    "protocolVersion": msg["params"]["protocolVersion"],
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": tool, "version": "1"},
                }
            elif method == "tools/list":
                result = {
                    "tools": [
                        {
                            "name": tool,
                            "description": tool,
                            "inputSchema": {"type": "object", "properties": {}},
                        }
                    ]
                }
            else:
                result = {}
            self.reply(json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": result}).encode())

    return _serve(Handler)


def _model(seen: list):
    class Handler(_Quiet):
        def do_GET(self):
            self.reply(
                json.dumps({"object": "list", "data": [{"id": MODEL, "object": "model"}]}).encode()
            )

        def do_POST(self):
            req = self.body()
            seen.append(req)
            base = {"id": "x", "object": "chat.completion.chunk", "created": 1, "model": MODEL}
            chunks = [{"role": "assistant", "content": "Hello there."}, None]
            out = (
                "".join(
                    "data: "
                    + json.dumps(
                        {
                            **base,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": c or {},
                                    "finish_reason": None if c else "stop",
                                }
                            ],
                        }
                    )
                    + "\n\n"
                    for c in chunks
                )
                + "data: [DONE]\n\n"
            )
            self.reply(out.encode(), "text/event-stream")

    return _serve(Handler)


async def drive(session: Session, out_dir: Path, label: str, **_: object):
    seen: list = []
    model = _model(seen)
    mcps = {name: _mcp(tool) for name, tool in SERVERS.items()}
    made: list[str] = []
    facts: dict = {}
    try:
        for row in api_get(session, "/api/providers/") or []:
            if row.get("display_name") == PROVIDER:
                api_delete(session, f"/api/providers/{row['id']}")
        for row in api_get(session, "/api/mcp/servers/") or []:
            if row.get("display_name") in SERVERS:
                api_delete(session, f"/api/mcp/servers/{row['id']}")
        pid = api_post(
            session,
            "/api/providers/",
            {
                "provider_type": "custom",
                "display_name": PROVIDER,
                "base_url": f"http://127.0.0.1:{model.server_port}/v1",
                "models": [MODEL],
                "available_models": [MODEL],
            },
        )["id"]
        made.append(f"/api/providers/{pid}")
        ids = {}
        for name, server in mcps.items():
            ids[name] = api_post(
                session,
                "/api/mcp/servers/",
                {
                    "display_name": name,
                    "url": f"http://127.0.0.1:{server.server_port}/mcp",
                    "is_enabled": True,
                },
            )["id"]
            made.append(f"/api/mcp/servers/{ids[name]}")
        now = int(time.time() * 1000)
        projects = {}
        for name, picks in PROJECTS.items():
            projects[name] = str(uuid.uuid4())
            api_post(
                session,
                "/api/chat/projects",
                {
                    "id": projects[name],
                    "name": name,
                    "mcpServerIds": [ids[p] for p in picks],
                    "createdAt": now,
                    "updatedAt": now,
                },
            )
            made.append(f"/api/chat/projects/{projects[name]}")
        init = seed_init_script(
            type(
                "A",
                (),
                {"access_token": session.access_token, "refresh_token": session.refresh_token},
            )(),
            [],
            connections_enabled = True,
            extra_local_storage = {
                "unsloth_chat_auto_title": "false",
                "unsloth_chat_last_external_checkpoint": f"external::{pid}::{MODEL}",
            },
        )
        shots: list[Path] = []
        async with open_chat(
            session.base_url, init_scripts = [init], viewport = (1000, 760), headless = True
        ) as sp:
            page = sp.page

            async def tools_from(name: str, project: str | None):
                await page.goto(
                    f"{session.base_url}/chat" + (f"?project={project}" if project else "")
                )
                await page.wait_for_function(
                    f"() => (localStorage.getItem('unsloth_chat_external_providers') || '').includes('{pid}')",
                    timeout = 60_000,
                )
                box = page.locator("form:has(textarea) textarea").first
                await box.wait_for(state = "visible", timeout = 60_000)
                await page.wait_for_timeout(2500)
                pill = page.locator('button[data-pill-label="MCP"]')
                on = await pill.count() > 0
                facts[f"{name}: MCP shown on"] = on
                if name in PROJECTS:
                    if on:
                        await pill.first.click()
                        await page.wait_for_timeout(1200)
                    shot = out_dir / f"{label}_{name.lower()}_new_chat.png"
                    await page.screenshot(path = str(shot), animations = "disabled")
                    shots.append(shot)
                    if on:
                        await page.keyboard.press("Escape")
                        await page.wait_for_timeout(300)
                start = len(seen)
                await box.click()
                await box.fill("Hello")
                await box.press("Enter")
                await page.get_by_text("Hello there.").last.wait_for(
                    state = "visible", timeout = 90_000
                )
                sent = [r for r in seen[start:] if r.get("messages")]
                names = sorted(
                    {
                        t["function"]["name"].split("__")[-1]
                        for r in sent
                        for t in r.get("tools") or []
                        if t["function"]["name"].split("__")[-1] in SERVERS.values()
                    }
                )
                facts[f"{name}: tools the model got"] = names

            await tools_from("Regular chat", None)
            for name in PROJECTS:
                await tools_from(name, projects[name])
            await tools_from("Regular chat afterwards", None)

            await page.goto(f"{session.base_url}/chat?project={projects['Coding']}")
            await page.wait_for_timeout(2500)
            await page.locator("button[data-active]").filter(has_text = "Settings").last.click()
            section = page.locator("section:has([data-project-server])").last
            await section.wait_for(state = "visible", timeout = 30_000)
            await section.scroll_into_view_if_needed()
            await page.wait_for_timeout(500)
            shot = out_dir / f"{label}_project_settings.png"
            await page.screenshot(path = str(shot), animations = "disabled")
            shots.append(shot)
            facts["settings: own apps switch"] = (
                await page.locator("[data-project-own-apps]").count() > 0
            )
        return shots, facts
    finally:
        print(label, json.dumps(facts, indent = 1), flush = True)
        for path in reversed(made):
            try:
                api_delete(session, path)
            except Exception as error:  # noqa: BLE001
                print("cleanup", path, error)
        for server in (model, *mcps.values()):
            server.shutdown()

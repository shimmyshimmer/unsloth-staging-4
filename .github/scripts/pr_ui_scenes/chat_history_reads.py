"""Open one saved thread and count full history downloads in the browser."""

from pathlib import Path
from uuid import uuid4

from playwright.async_api import async_playwright

from pr_ui_scenes._common import api_get, api_post
from pr_ui_scenes.chat_export_filename import _put
from studio_test_kit.auth import seed_init_script
from studio_test_kit.ui import open_chat


TITLE = "Coastal field notes"
FINAL = "The tide turns at 4:15 pm. Meet by the pier at 4:00."


def seed(session):
    thread = "field-" + uuid4().hex[:8]
    at = 1_790_000_000_000
    api_post(
        session,
        "/api/chat/threads",
        {
            "id": thread,
            "title": TITLE,
            "modelType": "base",
            "createdAt": at,
            "updatedAt": at,
            "modelId": "unsloth/Gemma-4-26B-A4B",
        },
    )
    path = f"/api/chat/threads/{thread}/messages"
    turns = [
        "Which landmarks should we record?",
        "Note each headland and the nearby tide pools. " * 100,
    ] * 398
    turns += [
        "What should we bring?",
        "Bring a notebook, a hand lens and waterproof boots.",
        "When is low tide on Saturday?",
        FINAL,
    ]
    messages = [
        {
            "id": f"{thread}-{i}",
            "threadId": thread,
            "parentId": f"{thread}-{i-1}" if i else None,
            "role": "assistant" if i % 2 else "user",
            "createdAt": at + i + 1,
            "content": [{"type": "text", "text": text}],
        }
        for i, text in enumerate(turns)
    ]
    _put(session, path, {"messages": messages, "pruneMissing": False})
    assert len(api_get(session, path)["messages"]) == len(messages)
    return path, len(messages)


async def measure(page, path):
    link = page.get_by_text(TITLE, exact = True).first
    await link.wait_for(state = "visible", timeout = 30000)
    reads = []
    page.on(
        "request",
        lambda req: reads.append(req) if req.method == "GET" and req.url.endswith(path) else None,
    )
    await link.click()
    await page.get_by_text(FINAL, exact = False).last.wait_for(state = "visible", timeout = 60000)
    await page.evaluate("() => document.fonts.ready")
    await page.wait_for_timeout(750)
    assert reads, "No messages GET during the click"
    sizes = []
    for request in reads:
        response = await request.response()
        assert response and response.status == 200
        data = await response.json()
        assert data["messages"][-1]["content"][0]["text"] == FINAL
        sizes.append(len(await response.body()))
    return {"requests": len(reads), "response_bytes": sum(sizes), "last_reply": FINAL}


async def drive(session, out_dir: Path, label: str, **kwargs):
    path, count = seed(session)
    init = seed_init_script(session, [])
    shot = out_dir / "open.png"
    async with open_chat(
        session.base_url,
        init_scripts = [init],
        viewport = (1160, 760),
        video_dir = out_dir,
        video_name = "open",
    ) as sp:
        page = sp.page
        try:
            facts = await measure(page, path)
        except Exception:
            await page.screenshot(path = str(out_dir / "unexpected.png"))
            raise
        n = facts["requests"]
        caption = f"Browser network  ·  {count} messages  ·  {n} history " + (
            "request" if n == 1 else "requests"
        )
        await page.evaluate(
            """text => {
          const box = document.createElement('div');
          box.textContent = text;
          Object.assign(box.style, {position:'fixed', top:'64px', right:'30px', zIndex:2147483647,
            font:'600 19px system-ui', background:'#16354b', color:'white', padding:'12px 18px', borderRadius:'9px'});
          document.body.appendChild(box);
        }""",
            caption,
        )
        await page.screenshot(path = str(shot))
    print(label, "Chromium", facts, flush = True)
    async with async_playwright() as p:
        for name, engine, options in [
            ("Firefox", p.firefox, {}),
            ("WebKit", p.webkit, {}),
            ("Edge", p.chromium, {"channel": "msedge"}),
        ]:
            browser = await engine.launch(**options)
            try:
                page = await browser.new_page(viewport = {"width": 1160, "height": 760})
                await page.add_init_script(init)
                await page.goto(session.base_url + "/chat", wait_until = "domcontentloaded")
                measured = await measure(page, path)
                print(label, name, measured, flush = True)
                facts[name] = measured["requests"]
                await page.screenshot(path = str(out_dir / f"{name}.png"))
            finally:
                await browser.close()
    return [shot], facts

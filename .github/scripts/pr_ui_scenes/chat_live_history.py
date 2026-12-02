"""Observe live chat history reconciliation while another client writes to Studio."""

from pathlib import Path
from uuid import uuid4

from playwright.async_api import TimeoutError as PlaywrightTimeout

from pr_ui_scenes._common import Session, api_post
from studio_test_kit.auth import seed_init_script
from studio_test_kit.ui import open_chat


async def drive(
    session: Session,
    out_dir: Path,
    label: str,
    *,
    change = "root",
    checkpoint = False,
):
    thread_id = f"ui-live-history-{uuid4().hex[:8]}"
    route = f"/api/chat/threads/{thread_id}"
    created = 1_767_225_600_000
    prompt = "Why do stage lights have colored filters?"
    original = "Colored filters change the mood and help separate areas of the stage."
    if change == "shorten":
        original = "Colored filters change the mood. They also help separate areas of the stage."
    edited = "How do blue filters change stage lighting?"
    updated = "Blue filters give the stage a cooler look."
    api_post(
        session,
        "/api/chat/threads",
        {
            "id": thread_id,
            "title": "Stage lighting",
            "modelType": "base",
            "createdAt": created,
            "updatedAt": created,
        },
    )

    async with open_chat(
        session.base_url, init_scripts = [seed_init_script(session, [])], viewport = (1200, 760)
    ) as browser:
        page = browser.page
        headers = {"Authorization": f"Bearer {session.access_token}"}

        async def write(
            client,
            key,
            parent,
            role,
            content,
            offset,
            manual = False,
        ):
            message_id = f"{thread_id}-{key}"
            query = "?allowGenerationEdit=true" if manual else ""
            response = await client.request.put(
                f"{session.base_url}{route}/messages/{message_id}{query}",
                headers = headers,
                data = {
                    "id": message_id,
                    "threadId": thread_id,
                    "role": role,
                    "parentId": f"{thread_id}-{parent}" if parent else None,
                    "createdAt": created + offset,
                    "content": [{"type": "text", "text": content}],
                    "metadata": {"revision": 1} if manual else {},
                },
            )
            assert response.ok, await response.text()
            return await response.json()

        await write(page, "u1", None, "user", prompt, 1)
        await write(page, "a1", "u1", "assistant", original, 2)
        await page.goto(
            f"{session.base_url}/chat?thread={thread_id}", wait_until = "domcontentloaded"
        )
        original_reply = page.get_by_text(original, exact = True)
        await original_reply.wait_for(timeout = 60_000)
        writer = await page.context.new_page()
        if change == "root":
            await write(writer, "u2", None, "user", edited, 3)
            await write(writer, "a2", "u2", "assistant", updated, 4)
            target = page.locator(".aui-user-branch-picker .aui-branch-picker-state")
        else:
            updated = "Colored filters change the mood."
            await write(writer, "a1", "u1", "assistant", updated, 2, manual = True)
            if checkpoint:
                saved = await write(writer, "a1", "u1", "assistant", original, 2)
                expected = updated if label.upper() == "AFTER" else original
                assert saved["content"] == [{"type": "text", "text": expected}], saved
                assert (saved["metadata"] or {}).get("revision", 0) == (
                    1 if label.upper() == "AFTER" else 0
                )
            target = page.get_by_text(updated, exact = True)
        await writer.close()

        async with page.expect_response(
            lambda response: response.url.endswith(f"{route}/messages")
            and response.request.method == "GET"
            and response.ok,
            timeout = 30_000,
        ):
            await page.evaluate("window.dispatchEvent(new Event('online'))")
        try:
            await target.wait_for(timeout = 8_000)
            applied = True
        except PlaywrightTimeout:
            applied = False

        assert applied == (label.upper() == "AFTER"), f"{label}: live update applied={applied}"
        if change == "root":
            await original_reply.wait_for(state = "visible")
            if applied:
                assert await target.inner_text() == "1/2"
                await (
                    page.locator(".aui-user-branch-picker")
                    .get_by_role("button", name = "Next")
                    .click()
                )
                await page.get_by_text(edited, exact = True).wait_for(state = "visible")
                await page.get_by_text(updated, exact = True).wait_for(state = "visible")
        elif not applied:
            await original_reply.wait_for(state = "visible")

        shot = out_dir / f"{label.lower()}_live_history.png"
        await page.screenshot(path = str(shot), full_page = False)
        facts = {"applied": applied, "visible_reply": updated if applied else original}
        if change == "root":
            facts["branch_count"] = 2 if applied else 1
        return [shot], facts

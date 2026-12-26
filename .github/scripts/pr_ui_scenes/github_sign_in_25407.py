"""An unpublished Git branch, with a local stand-in for the GitHub CLI."""

import os
import subprocess
import time
from pathlib import Path
from urllib.parse import quote

from pr_ui_scenes._common import api_get, api_post
from studio_test_kit.auth import seed_init_script
from studio_test_kit.ui import open_chat


async def drive(session, out_dir, label, **kwargs):
    home = Path(os.environ["WORKSPACE"]) / "temp" / "git-ui-25407"
    project = "git-panel-" + label.lower()
    path = "/api/chat/projects/" + project
    now = int(time.time() * 1000)
    api_post(
        session,
        "/api/chat/projects",
        dict(id = project, name = "Field Notes", createdAt = now, updatedAt = now),
    )
    work = Path(api_get(session, path)["rootPath"]).resolve()
    assert work.is_relative_to(home), work
    if not (work / ".git").exists():

        def git(*args):
            subprocess.run(["git", *args], check = True, cwd = work)

        git("init", "-q", "-b", "field-notes")
        git("config", "user.name", "Studio Demo")
        git("config", "user.email", "studio@example.invalid")
        (work / "notes.md").write_text("# Notes\n", encoding = "utf-8")
        git("add", "notes.md")
        git("commit", "-qm", "Start field notes")
        git("remote", "add", "origin", "https://github.com/example/field-notes.git")
        (work / "notes.md").write_text("# Notes\n\nCheck the trail map.\n", encoding = "utf-8")
    state = api_get(session, path + "/git")
    print(label, "branch", state.get("branch"), "remote", state.get("remoteUrl"), flush = True)
    assert state["branch"] == "field-notes" and not state["published"]
    shot = out_dir / "git-panel.png"
    init = seed_init_script(session, [], connections_enabled = False)
    async with open_chat(
        session.base_url,
        [init],
        video_dir = out_dir / "video",
        video_name = "git-panel",
        viewport = (1440, 900),
    ) as sp:
        page = sp.page
        try:
            await page.goto(
                session.base_url + "/chat?project=" + quote(project), wait_until = "domcontentloaded"
            )
            branch = page.locator('[data-summary-row="branch"]:visible').first
            await page.locator("[data-chat-summary-trigger]").first.wait_for(timeout = 30000)
            if not await branch.is_visible():
                await page.locator("[data-chat-summary-trigger]").first.click()
            await branch.wait_for(timeout = 25000)
            assert "field-notes" in await branch.inner_text()
            await branch.click()
            dock = page.locator("[data-git-dock]").first
            await dock.wait_for(timeout = 20000)
            await dock.get_by_text("Publish", exact = False).first.wait_for()
            card = dock.locator("[data-git-sign-in]")
            if label == "AFTER":
                await card.get_by_role("button", name = "Sign in to GitHub", exact = True).click()
                await card.locator("code").wait_for()
                assert (await card.locator("code").text_content()).strip() == "AB12-CD34"
            else:
                assert await card.count() == 0
            await page.mouse.move(12, 12)
            await page.evaluate("document.fonts.ready")
            await page.wait_for_timeout(400)
            box = await dock.bounding_box()
            assert box and box["width"] > 260
            h = min(460, box["y"] + box["height"])
            await page.screenshot(
                path = str(shot),
                animations = "disabled",
                clip = dict(x = box["x"], y = box["y"] + box["height"] - h, width = box["width"], height = h),
            )
            facts = {
                "branch": state["branch"],
                "publish": True,
                "signInCard": await card.count(),
                "deviceCode": await card.locator("code").count(),
            }
            if label == "AFTER":
                await card.get_by_role("button", name = "Cancel", exact = True).click()
                await card.get_by_role("button", name = "Sign in to GitHub", exact = True).wait_for()
                facts["cancelled"] = True
        except Exception:
            await page.screenshot(path = str(out_dir / "debug.png"))
            print((await page.locator("body").inner_text())[-1400:], flush = True)
            raise
    return [shot], facts

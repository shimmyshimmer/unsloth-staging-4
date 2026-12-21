from studio_test_kit.auth import seed_init_script
from playwright.async_api import async_playwright
import re


async def drive(session, out_dir, label, **kwargs):
    async with async_playwright() as pw:
        browser = await pw.chromium.launch()
        page = await browser.new_page(viewport = {"width": 1280, "height": 800})
        await page.add_init_script(
            seed_init_script(
                session, [], extra_local_storage = {"unsloth_show_loaded_models_indicator": "true"}
            )
        )
        drops = []

        async def drop(route):
            drops.append(route.request.method)
            await route.abort("connectionreset")

        pattern = re.compile(r"/api/chat/projects(?:\?.*)?$")
        await page.route(pattern, drop)
        status = re.compile(r"/api/inference/status(?:\?.*)?$")
        recents = re.compile(r"/api/chat/sidebar/rows$")
        others = []

        async def interrupt(route):
            others.append(route.request.url.split("/api/")[1])
            await route.abort("connectionreset")

        await page.route(status, interrupt)
        await page.route(recents, interrupt)
        await page.goto(session.base_url + "/projects", wait_until = "domcontentloaded")
        empty = page.get_by_text("Create your first project", exact = True)
        failed = page.get_by_text(re.compile(r"^Couldn't load projects\s*Retry$"))
        try:
            await empty.or_(failed).first.wait_for(timeout = 15000)
        except Exception:
            print(label, drops, (await page.locator("body").inner_text())[:700], flush = True)
            await page.screenshot(path = out_dir / "debug.png")
            raise
        error = await failed.count() > 0
        chats = page.get_by_text("Could not load chats. Retry", exact = True).first
        reconnect = page.get_by_text("Reconnecting...", exact = True).first
        if error:
            await chats.wait_for(timeout = 12000)
            await reconnect.wait_for(timeout = 12000)
        else:
            await page.wait_for_timeout(2400)
            assert not await chats.count() and not await reconnect.count()
        print(label, "blocked", others, flush = True)
        assert "chat/sidebar/rows" in others and "inference/status" in others
        await page.evaluate("document.fonts.ready")
        path = out_dir / f"{label}_projects.png"
        await page.screenshot(path = path, animations = "disabled")
        print(
            label,
            drops,
            "failed",
            error,
            (await page.locator("body").inner_text())[:400],
            flush = True,
        )
        assert drops and error == (label.lower() == "after")
        if error:
            await page.unroute(pattern, drop)
            await failed.get_by_role("button", name = "Retry", exact = True).click()
            await empty.wait_for(timeout = 15000)
            assert await failed.count() == 0
            await page.unroute(recents, interrupt)
            await chats.click()
            await page.get_by_text("No chats yet", exact = True).first.wait_for(timeout = 10000)
            await page.unroute(status, interrupt)
            await reconnect.wait_for(state = "hidden", timeout = 10000)
        await browser.close()
        return [path], {
            "failed": error,
            "attempts": len(drops),
            "retry_recovered": error,
            "chat_retry": error,
            "model_reconnected": error,
        }

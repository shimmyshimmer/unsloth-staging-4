from pr_ui_scenes._common import api_get, api_post
from studio_test_kit.auth import seed_init_script
from studio_test_kit.ui import open_chat


async def drive(session, out_dir, label, **kwargs):
    def row():
        return next(
            (r for r in api_get(session, "/api/accounts")["accounts"] if r["username"] == "alice"),
            None,
        )

    if not row():
        api_post(session, "/api/accounts", {"username": "alice"})
    path = out_dir / "permissions.png"
    async with open_chat(
        session.base_url,
        init_scripts = [seed_init_script(session, [])],
        viewport = (1280, 850),
        video_dir = out_dir,
        video_name = "accounts",
    ) as sp:
        page = sp.page
        await page.get_by_role("button", name = "Settings", exact = True).click()
        await page.get_by_test_id("settings-tab-accounts").click()
        manage = page.get_by_role("button", name = "Manage alice", exact = True)
        await manage.click()
        await page.get_by_text("Model access", exact = True).last.wait_for()
        item = page.get_by_role("menuitem", name = "Permissions", exact = True)
        available = await item.count()
        assert bool(available) == (label == "AFTER")
        if available:
            await item.click()
            dialog = page.get_by_role("dialog", name = "Permissions for alice")
            await dialog.wait_for()
            switches = dialog.get_by_role("switch")
            assert await switches.count() == 3
            mcp = dialog.locator("#account-permission-mcp")
            if await mcp.get_attribute("aria-checked") == "true":
                await mcp.click()
            await dialog.get_by_role("button", name = "Save").click()
            await page.get_by_text("Limited permissions", exact = True).wait_for()
            assert row()["permissions"] == {"mcp": False, "training": True, "export": True}
            await manage.click()
            await item.click()
            await dialog.wait_for()
            assert await mcp.get_attribute("aria-checked") == "false"
            box = await dialog.bounding_box()
        else:
            box = await page.get_by_role("menu").last.bounding_box()
        x = min(720, max(0, box["x"] + box["width"] / 2 - 280))
        y = min(330, max(0, box["y"] + box["height"] / 2 - 260))
        await page.screenshot(
            path = path, animations = "disabled", clip = {"x": x, "y": y, "width": 560, "height": 520}
        )
    return [path], {"permissions_item": bool(available), "saved": row().get("permissions")}

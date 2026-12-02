import asyncio
import re
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError

from playwright.async_api import expect

from pr_ui_scenes._common import Session, api_get, api_post
from studio_test_kit.auth import seed_init_script
from studio_test_kit.ui import open_chat


async def check_history_selection(session, page):
    def new_routine(name):
        return api_post(
            session,
            "/api/routines",
            {
                "name": name,
                "interval_minutes": 60,
                "enabled": False,
                "steps": [
                    {
                        "kind": "recipe",
                        "label": name,
                        "recipe": {
                            "recipe": {
                                "columns": [
                                    {
                                        "column_type": "sampler",
                                        "name": "topic",
                                        "sampler_type": "category",
                                        "params": {"values": ["sample"]},
                                    }
                                ]
                            },
                            "run": {"rows": 1},
                        },
                    }
                ],
            },
        )

    alpha, beta = await asyncio.gather(
        asyncio.to_thread(new_routine, "Alpha routine"),
        asyncio.to_thread(new_routine, "Beta routine"),
    )
    alpha_requested = asyncio.Event()
    release_alpha = asyncio.Event()

    def history(name):
        return {
            "runs": [
                {
                    "id": name,
                    "status": "completed",
                    "trigger": "manual",
                    "created_at": 1,
                    "step_statuses": [
                        {"kind": "recipe", "status": "completed", "label": f"{name} result"}
                    ],
                }
            ]
        }

    async def alpha_history(route):
        alpha_requested.set()
        await release_alpha.wait()
        await route.fulfill(json = history("Alpha"))

    async def beta_history(route):
        await route.fulfill(json = history("Beta"))

    await page.route(f"**/api/routines/{alpha['id']}/runs", alpha_history)
    await page.route(f"**/api/routines/{beta['id']}/runs", beta_history)
    await page.goto(f"{session.base_url}/routines", wait_until = "domcontentloaded")
    await page.get_by_role("button", name = re.compile(r"Alpha routine")).click()
    await asyncio.wait_for(alpha_requested.wait(), timeout = 10)
    await page.get_by_role("button", name = re.compile(r"All routines")).click()
    await page.get_by_role("button", name = re.compile(r"Beta routine")).click()
    await expect(page.get_by_text("Beta result", exact = True)).to_be_visible()
    async with page.expect_response(lambda response: f"/{alpha['id']}/runs" in response.url):
        release_alpha.set()
    await page.evaluate(
        "() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))"
    )
    await expect(page.get_by_role("heading", name = "Beta routine", exact = True)).to_be_visible()
    await expect(page.get_by_text("Beta result", exact = True)).to_be_visible()
    await expect(page.get_by_text("Alpha result", exact = True)).to_have_count(0)


async def drive(session: Session, out_dir: Path, label: str, **_):
    auth = SimpleNamespace(
        access_token = session.access_token,
        refresh_token = session.refresh_token,
    )
    shot = out_dir / "data-recipes.png"
    async with open_chat(
        session.base_url,
        init_scripts = [seed_init_script(auth, [])],
        viewport = (1200, 760),
        video_dir = out_dir,
    ) as studio:
        page = studio.page
        await page.goto(f"{session.base_url}/data-recipes", wait_until = "domcontentloaded")
        await expect(page.get_by_role("heading", name = "Data Recipes", exact = True)).to_be_visible()
        link = page.locator("main").get_by_role("link", name = "Routines", exact = True)
        present = label == "AFTER"
        await expect(link).to_have_count(int(present))
        try:
            payload = await asyncio.to_thread(api_get, session, "/api/routines")
        except HTTPError as exc:
            assert not present and exc.code == 404
            api_status = 404
        else:
            assert present and isinstance(payload.get("routines"), list)
            api_status = 200
        await studio.screenshot(shot, full_page = False)
        facts = {
            "data_recipes_routines_link": present,
            "routine_editor_reachable": False,
            "routine_api_status": api_status,
        }
        if present:
            await link.click()
            await expect(page.get_by_role("heading", name = "Routines", exact = True)).to_be_visible()
            await page.get_by_role("button", name = "Create routine", exact = True).first.click()
            await expect(page.get_by_role("heading", name = "Create a routine")).to_be_visible()
            await expect(page.get_by_role("textbox", name = "Routine name")).to_be_visible()
            await expect(page.get_by_role("combobox", name = "Schedule")).to_have_value("1440")
            await studio.screenshot(out_dir / "routine-editor.png", full_page = False)
            facts["routine_editor_reachable"] = True
            await check_history_selection(session, page)
            facts["history_stays_with_selected_routine"] = True
    return [shot], facts

from pathlib import Path

from playwright.async_api import expect

from studio_test_kit.auth import seed_init_script
from studio_test_kit.ui import open_chat

from ._common import Session

MODEL = "unsloth/Qwen3-0.6B"
STORAGE = "unsloth_training_config_v1"


async def drive(session: Session, out_dir: Path, label: str) -> tuple[list[Path], dict]:
    draft = {
        "state": {
            "selectedModel": MODEL,
            "modelDefaultsAppliedFor": MODEL,
            "modelType": "text",
        },
        "version": 24,
    }
    init = seed_init_script(session, [], extra_local_storage = {STORAGE: draft})
    async with open_chat(
        session.base_url,
        init_scripts = [init],
        video_dir = out_dir,
        video_name = "recipe-reset",
    ) as studio:
        page = studio.page
        await page.goto(f"{session.base_url}/studio", wait_until = "domcontentloaded")
        await page.get_by_role("tab", name = "Advanced", exact = True).click(timeout = 60_000)
        await page.get_by_role("tab", name = "Schedule", exact = True).click()
        fields = [
            page.get_by_text(name, exact = True).locator("..")
            for name in ("Eval Steps", "Early Stopping Patience")
        ]
        eval_steps, patience = [row.get_by_role("spinbutton") for row in fields]
        await eval_steps.fill("0.1")
        await patience.fill("2")
        await expect(eval_steps).to_have_value("0.1")
        await expect(patience).to_have_value("2")
        async with page.expect_response(
            lambda response: "/api/models/config/" in response.url and response.ok
        ):
            await page.get_by_role("button", name = "Reset to defaults", exact = True).click()
        await page.wait_for_function(
            "([key, model]) => JSON.parse(localStorage.getItem(key)).state.modelDefaultsAppliedFor === model",
            arg = [STORAGE, MODEL],
        )
        values = (await eval_steps.input_value(), await patience.input_value())
        assert values == {"BEFORE": ("0.1", "2"), "AFTER": ("0", "0")}[label], values
        patience_disabled = await patience.is_disabled()
        assert patience_disabled == (label == "AFTER")
        await fields[0].scroll_into_view_if_needed()
        top, bottom = [await row.bounding_box() for row in fields]
        assert top and bottom
        shot = out_dir / "evaluation-reset.png"
        await page.screenshot(
            path = str(shot),
            clip = {
                "x": top["x"],
                "y": top["y"],
                "width": top["width"],
                "height": bottom["y"] + bottom["height"] - top["y"],
            },
        )
    return [shot], {
        "eval_steps": values[0],
        "early_stopping_patience": values[1],
        "patience_disabled": patience_disabled,
    }

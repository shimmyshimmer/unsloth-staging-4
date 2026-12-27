"""Run with --studio-env BASH_ENV=$WORKSPACE/temp/27319_env.sh to mount the read-only root."""

from pr_ui_scenes._common import api_get
from studio_test_kit import open_chat, seed_init_script


async def drive(session, out_dir, label, **kwargs):
    data = api_get(session, "/api/system")
    facts = {key: data[key] for key in ("disk", "models_disk")}
    print(label, facts, flush = True)
    before = label == "BEFORE"
    assert data["disk"]["total_gb"] == (0.04 if before else 1021.4)
    if before:
        assert data["disk"]["percent_used"] == 100 and data["models_disk"]["total_gb"] == 1021.4
    else:
        assert data["models_disk"] is None
    async with open_chat(
        session.base_url,
        init_scripts = [seed_init_script(session, [])],
        video_dir = out_dir,
        video_name = "system",
        viewport = (1440, 970),
    ) as sp:
        page = sp.page
        await page.get_by_role("button", name = "Settings", exact = True).click()
        await page.get_by_test_id("settings-tab-resources").click()
        grid = (
            page.locator("div.grid.gap-3.py-3")
            .filter(has = page.get_by_text("Disk", exact = True))
            .first
        )
        await grid.get_by_text("1021.4 GB", exact = False).first.wait_for()
        await page.evaluate("document.fonts.ready")
        text = await grid.inner_text()
        print(text[:450])
        assert ("0.04 GB / 0.04 GB" in text) == before
        assert text.count("1021.4 GB") == 1
        shot = out_dir / "disks.png"
        box = await grid.bounding_box()
        disk = await grid.locator(":scope > div").nth(2).bounding_box()
        await page.screenshot(
            path = str(shot),
            animations = "disabled",
            clip = {
                "x": box["x"],
                "y": disk["y"] - 6,
                "width": box["width"],
                "height": disk["height"] + 12,
            },
        )
    return [shot], facts

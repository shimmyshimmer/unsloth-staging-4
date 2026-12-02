"""Capture the voice passed through Studio's chat Read aloud button."""

from pathlib import Path

from pr_ui_scenes._common import Session
from pr_ui_scenes.chat_export_filename import THREAD_ID, _seed
from studio_test_kit.auth import seed_init_script
from studio_test_kit.ui import open_chat


VOICE_FIXTURE = """(() => {
  const voices = [
    { name: 'Google Deutsch', lang: 'de-DE', default: true },
    { name: 'Google US English', lang: 'en-US', default: false },
  ].map(voice => ({ ...voice, voiceURI: voice.name, localService: false }));
  Object.defineProperty(navigator, 'language', { value: 'en-US' });
  Object.defineProperty(navigator, 'languages', { value: ['en-US', 'en'] });
  Object.defineProperty(window, 'SpeechSynthesisUtterance', { value: class extends EventTarget {
    constructor(text) { super(); this.text = text; }
  } });
  Object.defineProperty(window, 'speechSynthesis', { value: Object.assign(new EventTarget(), {
    getVoices: () => voices,
    cancel: () => {},
    speak: utterance => {
      window.__readAloud = { voice: utterance.voice?.name, lang: utterance.lang, text: utterance.text };
      utterance.dispatchEvent(new Event('start'));
    },
  }) });
})();"""


async def drive(session: Session, out_dir: Path, label: str, **_: object):
    _seed(session)
    auth = seed_init_script(session, [])
    async with open_chat(
        session.base_url, init_scripts = [auth, VOICE_FIXTURE], viewport = (1050, 700), headless = True
    ) as browser:
        page = browser.page
        await page.goto(
            f"{session.base_url}/chat?thread={THREAD_ID}", wait_until = "domcontentloaded"
        )
        await page.get_by_text("Males use the mandibles").first.hover(timeout = 60_000)
        await page.get_by_role("button", name = "Read aloud", exact = True).click()
        await page.wait_for_function("window.__readAloud?.voice")
        facts = await page.evaluate("window.__readAloud")
        if "Males use the mandibles" not in facts["text"]:
            raise RuntimeError(f"Unexpected utterance in {label}: {facts!r}")
        await page.evaluate(
            """({ voice, lang }) => {
            const caption = document.createElement('div');
            caption.textContent = `Test recording · Browser en-US · Voice ${voice} (${lang})`;
            Object.assign(caption.style, { position: 'fixed', left: '50%', bottom: '18px',
              transform: 'translateX(-50%)', zIndex: 2147483647, padding: '10px 14px',
              background: '#172032', color: 'white', font: '600 15px system-ui',
              borderRadius: '8px', whiteSpace: 'nowrap' });
            document.body.append(caption);
        }""",
            facts,
        )
        shot = out_dir / f"{label.lower()}_read_aloud.png"
        await page.screenshot(path = str(shot), full_page = False)
    return [shot], facts

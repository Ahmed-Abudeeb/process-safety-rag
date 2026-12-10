"""Take README screenshots of the running Streamlit app with Playwright.

Usage (app must be running: ``streamlit run app/streamlit_app.py --server.port 8501``)::

    python scripts/screenshot_app.py "What caused the KMCO isobutylene release?" docs/screenshot_answer.png
"""

from __future__ import annotations

import sys

from playwright.sync_api import sync_playwright


def main(question: str, out: str, url: str = "http://localhost:8501") -> None:
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1400, "height": 1100}, device_scale_factor=2)
        page.goto(url, wait_until="networkidle")
        page.wait_for_selector("textarea", timeout=120_000)
        page.fill("textarea", question)
        page.keyboard.press("Enter")
        page.wait_for_selector("text=Sources cited", timeout=300_000)
        page.get_by_text("Retrieved passages").first.click()
        page.wait_for_timeout(1500)
        page.screenshot(path=out, full_page=True)
        browser.close()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

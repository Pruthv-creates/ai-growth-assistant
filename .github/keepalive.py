"""Open the deployed Streamlit app in a headless browser so Streamlit Community Cloud sees a real visit.

A plain HTTP request is not enough: the app only counts as used when a browser opens it, and a sleeping
app shows a "get this app back up" button that has to be clicked. Run by .github/workflows/keepalive.yml.
"""
import os
import sys

from playwright.sync_api import TimeoutError as PlaywrightTimeout
from playwright.sync_api import sync_playwright

URL = os.environ.get("APP_URL", "").strip()
READY_TEXT = "System status"  # shown in the app's sidebar once the pipeline has loaded


def app_ready(page) -> bool:
    # the app is rendered inside an iframe on *.streamlit.app, so look in every frame
    return any(f.locator(f"text={READY_TEXT}").count() for f in page.frames)


def main() -> int:
    if not URL:
        print("APP_URL is not set")
        return 1
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.goto(URL, wait_until="domcontentloaded", timeout=120_000)
        wake = page.get_by_role("button", name="Yes, get this app back up!")
        try:
            wake.wait_for(timeout=15_000)
            print("App was asleep: waking it up")
            wake.click()
        except PlaywrightTimeout:
            print("App was awake")
        for _ in range(60):  # up to ~5 minutes for a cold start
            if app_ready(page):
                print("App is up")
                browser.close()
                return 0
            page.wait_for_timeout(5_000)
        page.screenshot(path="keepalive-failed.png", full_page=True)
        browser.close()
        print("App did not finish loading in time")
        return 1


if __name__ == "__main__":
    sys.exit(main())

"""take a screenshot of the running streamlit page with headless chrome (dev helper, needs playwright)"""

import sys

from playwright.sync_api import sync_playwright

url = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8501"
out = sys.argv[2] if len(sys.argv) > 2 else "docs/img/app.png"

with sync_playwright() as p:
    browser = p.chromium.launch(channel="chrome", headless=True)  # uses the installed chrome, no browser download
    page = browser.new_page(viewport={"width": 1400, "height": 1000})
    page.goto(url)
    page.wait_for_selector("[data-testid='stMetric']", timeout=180_000)  # wait until the model is trained and metrics drawn
    page.wait_for_selector("[data-testid='stImage'] img, [data-testid='stPyplot'] img, img", timeout=60_000)
    page.wait_for_timeout(1500)
    page.screenshot(path=out, full_page=True)
    browser.close()
print(f"saved {out}")

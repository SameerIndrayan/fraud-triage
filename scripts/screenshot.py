"""capture the running streamlit page with headless chrome: a full page png and a short gif (dev helper, needs playwright)

python scripts/screenshot.py http://localhost:8501 docs/img/app_full.png docs/img/app_demo.gif
"""

import io
import sys

from PIL import Image

WIDTH = 1400  # browser width, same as the old screenshot
HEIGHT = 1000  # browser height for the gif frames
IDLE = "[data-testid='stApp'][data-test-script-state='notRunning']"  # streamlit sets this when a rerun is finished
GRID_HEADER = 36  # st.dataframe header height in px (glide grid, default theme)
GRID_ROW = 35  # st.dataframe row height in px
GRID_CHECKBOX_X = 17  # middle of the row selection checkbox column


def row_click_point(box, row):
    """middle of the selection checkbox of a visible queue row, box is the dataframe bounding box"""
    return box["x"] + GRID_CHECKBOX_X, box["y"] + GRID_HEADER + GRID_ROW * row + GRID_ROW / 2  # row 0 is the first data row


def fee_presses(start, end, step):
    """arrow key presses that move a slider from start to end, positive is right"""
    n = (end - start) / step
    if abs(n - round(n)) > 1e-9:  # the slider can only land on its steps
        raise ValueError(f"{end} is not reachable from {start} in steps of {step}")
    return int(round(n))


def save_gif(frames, out, durations, width=900):
    """shrink the png frames to width and write them as a looping gif, durations in ms per frame"""
    if len(frames) != len(durations):
        raise ValueError("one duration per frame")
    small = []
    for png in frames:
        im = Image.open(io.BytesIO(png)).convert("RGB")
        h = round(im.height * width / im.width)  # keep the aspect ratio
        small.append(im.resize((width, h), Image.LANCZOS))
    sheet = Image.new("RGB", (width, sum(im.height for im in small)))  # all frames stacked so the palette sees every colour
    top = 0
    for im in small:
        sheet.paste(im, (0, top))
        top += im.height
    pal = sheet.quantize(colors=256, method=Image.MEDIANCUT)  # one palette for all frames so colours do not flicker
    gif = [im.quantize(palette=pal, dither=Image.NONE) for im in small]
    gif[0].save(out, save_all=True, append_images=gif[1:], duration=list(durations), loop=0, optimize=True)
    return out


def wait_idle(page):
    page.wait_for_timeout(600)  # give the rerun time to start
    page.wait_for_selector(IDLE, timeout=180_000)
    page.wait_for_timeout(800)  # let the charts paint


def full_page(page, out):
    """streamlit scrolls inside its own container, so grow the window to the content height instead of full_page=True"""
    h = page.evaluate("document.querySelector(\"[data-testid='stMain']\").scrollHeight")
    page.set_viewport_size({"width": WIDTH, "height": int(h)})
    wait_idle(page)
    page.screenshot(path=out)
    page.set_viewport_size({"width": WIDTH, "height": HEIGHT})
    return int(h)


def demo_frames(page, fees=(5.0, 7.5, 10.0), row=9):
    """fee slider moved, an alert picked in the queue, its shap waterfall shown. returns (png bytes, ms) pairs"""
    shots = [(page.screenshot(), 2000)]  # the page as it opens, fee 5
    fee = page.locator("[data-testid='stSlider'] input[type='range']").first  # first sidebar slider is the fee
    step = float(fee.get_attribute("step"))
    for a, b in zip(fees, fees[1:]):
        fee.focus()
        for _ in range(fee_presses(a, b, step)):
            page.keyboard.press("ArrowRight")
        wait_idle(page)
        shots.append((page.screenshot(), 1500))
    grid = page.locator("[data-testid='stDataFrame']")
    grid.scroll_into_view_if_needed()
    wait_idle(page)
    shots.append((page.screenshot(), 1500))  # the queue before a pick, waterfall of the top alert below
    x, y = row_click_point(grid.bounding_box(), row)
    page.mouse.click(x, y)
    page.wait_for_selector(f"h3:has-text('why alert {row + 1} of')", timeout=60_000)  # the heading names the picked row
    wait_idle(page)
    shots.append((page.screenshot(), 1500))
    page.mouse.move(WIDTH // 2, 5)  # off the grid so its hover toolbar goes away
    page.locator("[data-testid='stImage']").last.scroll_into_view_if_needed()  # the waterfall is the last image on the page
    wait_idle(page)
    shots.append((page.screenshot(), 3500))  # hold the shap chart longest
    return shots


def main(argv):
    from playwright.sync_api import sync_playwright  # dev only, tests import the helpers above without it

    url = argv[1] if len(argv) > 1 else "http://localhost:8501"
    png_out = argv[2] if len(argv) > 2 else "docs/img/app_full.png"
    gif_out = argv[3] if len(argv) > 3 else "docs/img/app_demo.gif"
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)  # uses the installed chrome, no browser download
        page = browser.new_page(viewport={"width": WIDTH, "height": HEIGHT})
        page.goto(url)
        page.wait_for_selector("[data-testid='stMetric']", timeout=180_000)  # wait until the scores are loaded and metrics drawn
        wait_idle(page)
        h = full_page(page, png_out)
        print(f"saved {png_out} ({WIDTH} x {h})")
        page.goto(url)  # fresh session so the gif starts from the defaults
        page.wait_for_selector("[data-testid='stMetric']", timeout=180_000)
        wait_idle(page)
        shots = demo_frames(page)
        browser.close()
    save_gif([s for s, _ in shots], gif_out, [d for _, d in shots])
    print(f"saved {gif_out} ({len(shots)} frames)")


if __name__ == "__main__":
    main(sys.argv)

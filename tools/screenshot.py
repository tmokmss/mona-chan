"""Headless render check: opens index.html, clicks a few controls, saves screenshots.

Usage:
  pip install playwright && playwright install chromium
  python3 -m http.server 8765 &        # run from the repo root
  python3 tools/screenshot.py          # writes shots/*.png and prints page errors

Uses SwiftShader (software WebGL), so it works without a GPU. MSAA and
alphaToCoverage may look rougher than in a real browser.
"""
import asyncio
import os
from playwright.async_api import async_playwright

URL = os.environ.get("URL", "http://localhost:8765/index.html")
OUT = "shots"


async def main():
    os.makedirs(OUT, exist_ok=True)
    async with async_playwright() as p:
        b = await p.chromium.launch(args=["--use-gl=swiftshader", "--enable-webgl", "--ignore-gpu-blocklist"])
        pg = await b.new_page(viewport={"width": 1100, "height": 900})
        errors = []
        pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.on("console", lambda m: m.type == "error" and errors.append(m.text))
        await pg.goto(URL)
        await pg.wait_for_timeout(3000)
        await pg.screenshot(path=f"{OUT}/1-rest.png")
        await pg.click("#bFuku")
        await pg.wait_for_timeout(2500)
        await pg.screenshot(path=f"{OUT}/2-puffed.png")
        await pg.fill("#wind", "0.9")
        await pg.dispatch_event("#wind", "input")
        await pg.wait_for_timeout(1500)
        await pg.screenshot(path=f"{OUT}/3-wind.png")
        await pg.click("#bHop")
        await pg.wait_for_timeout(1200)
        await pg.screenshot(path=f"{OUT}/4-back.png")
        print("feathers:", await pg.inner_text("#cnt"))
        print("errors:", errors or "none")
        await b.close()


asyncio.run(main())

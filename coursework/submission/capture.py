"""Скриншоты и демо-видео (≤30 с) Streamlit-приложения курсовой.
Нужен запущенный Streamlit на http://localhost:8501.
Запуск: .docvenv\\Scripts\\python coursework\\submission\\capture.py  → img/*.png, demo.mp4"""
import shutil
import subprocess
import time
from pathlib import Path

import imageio_ffmpeg
from playwright.sync_api import sync_playwright

HERE = Path(__file__).parent
IMG = HERE / "img"
IMG.mkdir(exist_ok=True)
URL = "http://localhost:8501"


def wait_ready(page):
    page.goto(URL)
    page.wait_for_selector("input[type=text]", timeout=60000)
    time.sleep(2)


def ask(page, text, delay=0):
    box = page.locator("input[type=text]").first
    box.click()
    box.fill("")
    if delay:
        box.type(text, delay=delay)
    else:
        box.fill(text)
    box.press("Enter")
    page.wait_for_timeout(500)
    page.wait_for_selector("text=Топ-5 групп", timeout=60000)
    page.wait_for_timeout(2500)


with sync_playwright() as p:
    browser = p.chromium.launch()
    # скриншоты
    page = browser.new_page(viewport={"width": 1500, "height": 1000}, device_scale_factor=1)
    wait_ready(page)
    page.screenshot(path=str(IMG / "app_start.png"))
    for name, text in [("app_cable.png", "Кабель ВВГнг-LS 3x2,5"),
                       ("app_server.png", "Сервер DELL PowerEdge R650 2x Xeon Silver 4314"),
                       ("app_error.png", "Кроссовки мужские кожаные")]:
        ask(page, text)
        page.screenshot(path=str(IMG / name), full_page=True)
    page.close()

    # видео ≤ 30 с
    tmp = HERE / "_video"
    shutil.rmtree(tmp, ignore_errors=True)
    ctx = browser.new_context(viewport={"width": 1280, "height": 800}, record_video_dir=str(tmp),
                              record_video_size={"width": 1280, "height": 800})
    page = ctx.new_page()
    t0 = time.time()
    wait_ready(page)
    ask(page, "Кабель ВВГнг-LS 3x2,5", delay=70)
    page.mouse.wheel(0, 350)
    page.wait_for_timeout(2500)
    page.mouse.wheel(0, -350)
    ask(page, "Ноутбук Lenovo IdeaPad 3 15.6", delay=60)
    page.wait_for_timeout(1500)
    ask(page, "Доска обрезная сосна 50x150", delay=60)
    page.wait_for_timeout(1500)
    print("видео, с:", round(time.time() - t0, 1))
    ctx.close()
    browser.close()

webm = next(tmp.glob("*.webm"))
ff = imageio_ffmpeg.get_ffmpeg_exe()
subprocess.run([ff, "-y", "-v", "error", "-i", str(webm), "-t", "30", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(HERE / "demo.mp4")], check=True)
shutil.rmtree(tmp, ignore_errors=True)
print("ok:", sorted(x.name for x in IMG.glob("app_*.png")), (HERE / "demo.mp4").stat().st_size)

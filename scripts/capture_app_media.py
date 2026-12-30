"""Take the README screenshots and the GIF from the local browser version (needs Google Chrome)."""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path

import httpx
import uvicorn
from PIL import Image, ImageDraw, ImageFont

from tinsel_grid.llm import ROOT
from tinsel_grid.server import app

CHROME_BIN = (
    os.environ.get("CHROME_BIN")
    or shutil.which("google-chrome")
    or shutil.which("chromium")
    or "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
)
OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _chrome_shot(url: str, dest: Path, *, width: int = 1440, height: int = 860, budget_ms: int = 4500) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        CHROME_BIN,
        "--headless=new",
        "--disable-gpu",
        "--hide-scrollbars",
        "--force-device-scale-factor=2",
        f"--window-size={width},{height}",
        f"--virtual-time-budget={budget_ms}",
        f"--screenshot={dest}",
        url,
    ]
    subprocess.run(cmd, check=True, capture_output=True, timeout=45)


def _caption_banner(img: Image.Image, step_badge: str, caption: str) -> Image.Image:
    w, h = img.size
    bar_h = 68
    canvas = Image.new("RGB", (w, h + bar_h), (15, 23, 42))
    canvas.paste(img.convert("RGB"), (0, 0))
    draw = ImageDraw.Draw(canvas)
    try:
        font_b = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 24)
        font_c = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 22)
    except Exception:
        font_b = ImageFont.load_default()
        font_c = font_b

    draw.rounded_rectangle([(22, h + 14), (252, h + 54)], radius=10, fill=(109, 40, 217))
    draw.text((38, h + 20), step_badge, fill=(255, 255, 255), font=font_b)
    draw.text((296, h + 21), caption, fill=(241, 245, 249), font=font_c)
    return canvas


def main() -> None:
    if not Path(CHROME_BIN).exists():
        raise RuntimeError(f"Google Chrome binary not found at {CHROME_BIN}")

    port = _free_port()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    th = threading.Thread(target=server.run, daemon=True)
    th.start()

    base = f"http://127.0.0.1:{port}"
    for _ in range(50):
        try:
            if httpx.get(f"{base}/api/status", timeout=1.0).status_code == 200:
                break
        except Exception:
            time.sleep(0.15)

    scenes = [
        ("ui_1_lookup.png", f"{base}/?sheet=holiday_warehouse&preset=wh_lookup_nov&copilot=1", "Fact",
         "Already in the table, so it is read with SQL. The language model alone guesses."),
        ("ui_2_stockout.png", f"{base}/?sheet=holiday_warehouse&preset=wh_compound_drag", "Risk",
         "Not in the table: TabPFN-4 predicts demand and compares it with the stock"),
        ("ui_3_edit.png", f"{base}/?sheet=holiday_warehouse&preset=wh_compound_drag&edit_inbound=1500", "Edit a cell",
         "More stock is on its way: the risk is recalculated"),
        ("ui_4_cars.png", f"{base}/?sheet=used_cars_market&preset=car_audit_drag", "Is this normal?",
         "Every cell is filled, but fair prices still need a prediction from similar cars"),
        ("ui_5_clarify.png", f"{base}/?sheet=used_cars_market&preset=car_ambiguous", "Unclear",
         "Tinsel asks back instead of picking a meaning"),
    ]

    frames: list[Image.Image] = []
    for fname, url, badge, cap in scenes:
        dest = FIG_DIR / fname
        print(f"Capturing {fname} ...")
        _chrome_shot(url, dest)
        im = Image.open(dest)
        captioned = _caption_banner(im, badge, cap)
        # Downsample cleanly to 1200px wide for crisp, lightweight README GIF
        target_w = 1200
        target_h = int(round(captioned.height * (target_w / captioned.width)))
        resized = captioned.resize((target_w, target_h), Image.Resampling.LANCZOS)
        frames.append(resized.quantize(colors=128, method=Image.Quantize.MEDIANCUT))

    gif_path = OUT_DIR / "tinsel_demo.gif"
    frames[0].save(
        gif_path,
        save_all=True,
        append_images=frames[1:],
        duration=[2800, 3400, 3200, 3400, 2800],
        loop=0,
        optimize=True,
    )
    print(f"Saved animated demo GIF: {gif_path} ({gif_path.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()

"""
Capture a GIF of the mini-gpu-broker live dashboard.

Requires (install once):
    uv pip install playwright pillow
    playwright install chromium

Usage:
    # Basic — captures 30 s of the idle dashboard
    python tools/capture_gif.py

    # While jobs are running (open a second terminal and run examples/submit.py first)
    python tools/capture_gif.py --duration 45 --fps 3 --output dashboard.gif

    # Narrow width for a smaller file
    python tools/capture_gif.py --width 1280 --duration 30 --fps 2
"""
from __future__ import annotations

import argparse
import io
import time
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright


def capture(
    url: str,
    duration: float,
    fps: float,
    width: int,
    height: int,
    output: Path,
) -> None:
    interval = 1.0 / fps
    n_frames = int(duration * fps)
    frames: list[Image.Image] = []

    print(f"Opening {url} at {width}×{height} …")
    with sync_playwright() as pw:
        browser = pw.chromium.launch(args=["--no-sandbox"])
        page = browser.new_page(viewport={"width": width, "height": height})
        page.goto(url, wait_until="networkidle", timeout=15_000)
        # Let the first poll cycle render before we start shooting
        time.sleep(1.2)

        print(f"Recording {n_frames} frames at {fps} fps ({duration:.0f} s total) …")
        for i in range(n_frames):
            png_bytes = page.screenshot(full_page=False)
            img = Image.open(io.BytesIO(png_bytes))
            # Quantise to 256 colours for GIF; LANCZOS for clean text
            img = img.convert("RGB")
            frames.append(img)
            print(f"\r  frame {i + 1:3d}/{n_frames}", end="", flush=True)
            if i < n_frames - 1:
                time.sleep(interval)

        browser.close()

    print(f"\nQuantising and saving → {output} …")
    # Convert each frame to palette mode (256 colours, adaptive)
    palette_frames = [
        f.quantize(colors=256, method=Image.Quantize.MEDIANCUT) for f in frames
    ]
    frame_duration_ms = int(1000 / fps)
    palette_frames[0].save(
        output,
        save_all=True,
        append_images=palette_frames[1:],
        loop=0,
        duration=frame_duration_ms,
        optimize=True,
    )
    size_kb = output.stat().st_size // 1024
    print(f"Done  {output}  ({size_kb} KB, {len(frames)} frames @ {fps} fps)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Capture dashboard as GIF")
    parser.add_argument("--url",      default="http://localhost:8000")
    parser.add_argument("--duration", type=float, default=30.0,
                        help="Recording length in seconds (default 30)")
    parser.add_argument("--fps",      type=float, default=2.0,
                        help="Frames per second (default 2; 3 is smoother but larger)")
    parser.add_argument("--width",    type=int,   default=1440)
    parser.add_argument("--height",   type=int,   default=860)
    parser.add_argument("--output",   type=Path,  default=Path("dashboard.gif"))
    args = parser.parse_args()

    capture(
        url=args.url,
        duration=args.duration,
        fps=args.fps,
        width=args.width,
        height=args.height,
        output=args.output,
    )


if __name__ == "__main__":
    main()

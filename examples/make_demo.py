"""Create a tiny two-domain input for exercising the CLI on synthetic images."""

import argparse
from pathlib import Path

from PIL import Image, ImageDraw


def render(frame, video, domain):
    image = Image.new("RGB", (96, 96), ("navy", "darkgreen")[domain])
    x = 12 + 12 * frame
    y = 20 + 12 * video
    ImageDraw.Draw(image).ellipse((x - 8, y - 8, x + 8, y + 8), fill="orange")
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("demo"))
    root = parser.parse_args().output
    root.mkdir(parents=True, exist_ok=False)
    for domain in range(2):
        with (root / f"source{domain}.txt").open("w", encoding="utf-8") as stream:
            for video in range(5):
                frames = [render(t, video, domain) for t in range(6)]
                for kind in ("real", "mixed"):
                    folder = Path(f"source{domain}") / kind / f"video{video}"
                    (root / folder).mkdir(parents=True)
                    for t, frame in enumerate(frames):
                        label = int(kind == "mixed" and t in (1, 3))
                        if label:
                            frame = Image.blend(frames[t - 1], frames[t + 1], 0.5)
                        path = folder / f"{t}.png"
                        frame.save(root / path)
                        stream.write(f"{path.as_posix()} {label}\n")
    print(f"Wrote synthetic frames and lists to {root}")


if __name__ == "__main__":
    main()

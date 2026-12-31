"""Build sliding windows from a chronological list of frame paths and labels."""

import argparse
import os
from collections import defaultdict
from pathlib import Path


def prepare_index(input_path, output_path, frames=6, stride=1, root=None):
    """Group by video directory, preserving the order of frames in the input."""
    if frames < 1 or stride < 1:
        raise ValueError("frames and stride must be positive")
    source, target = Path(input_path), Path(output_path)
    if source.resolve() == target.resolve():
        raise ValueError("input and output must differ")

    read_base = Path(root) if root is not None else source.parent
    write_base = Path(root) if root is not None else target.parent
    videos = defaultdict(list)
    with source.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            fields = line.split()
            if not fields:
                continue
            if len(fields) != 2 or fields[1] not in ("0", "1"):
                raise ValueError(f"{source}:{number}: expected a path without spaces and 0 or 1")
            path = Path(os.path.abspath(read_base / fields[0]))
            if not path.is_file():
                raise FileNotFoundError(f"{source}:{number}: missing frame {path}")
            relative = Path(os.path.relpath(path, write_base)).as_posix()
            if any(char.isspace() for char in relative):
                raise ValueError(f"{source}:{number}: paths in the index cannot contain whitespace")
            videos[path.parent].append((relative, int(fields[1])))

    if not any(len(video) >= frames for video in videos.values()):
        raise ValueError(f"{source}: no video has {frames} frames")

    target.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with target.open("w", encoding="utf-8") as stream:
        for video in videos.values():
            for start in range(0, len(video) - frames + 1, stride):
                window = video[start:start + frames]
                pairs = " ".join(f"{path}:{label}" for path, label in window)
                label = max(label for _, label in window)
                stream.write(f"{pairs} {label}\n")
                count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="One path and label per line")
    parser.add_argument("--output", required=True, type=Path, help="Window index to write")
    parser.add_argument("--frames", type=int, default=6)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument(
        "--root", type=Path,
        help="Base for relative frame paths in both lists (default: each list's directory)",
    )
    args = parser.parse_args()
    try:
        count = prepare_index(args.input, args.output, args.frames, args.stride, args.root)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"Wrote {count} windows to {args.output}")


if __name__ == "__main__":
    main()

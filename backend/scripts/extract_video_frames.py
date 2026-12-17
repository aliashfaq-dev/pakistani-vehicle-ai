from __future__ import annotations

import argparse
from pathlib import Path

import cv2


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract representative frames from Pakistani road videos for manual annotation.")
    parser.add_argument("video", help="Path to input video")
    parser.add_argument("--output", default="dataset_frames")
    parser.add_argument("--every-seconds", type=float, default=1.5)
    parser.add_argument("--max-frames", type=int, default=500)
    args = parser.parse_args()
    if args.every_seconds <= 0:
        raise SystemExit("--every-seconds must be greater than zero")
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit("Could not open input video")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    interval = max(1, int(fps * args.every_seconds))
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    frame_no = saved = 0
    try:
        while saved < args.max_frames:
            ok, frame = cap.read()
            if not ok: break
            if frame_no % interval == 0:
                path = out / f"frame_{frame_no:08d}.jpg"
                if cv2.imwrite(str(path), frame): saved += 1
            frame_no += 1
    finally:
        cap.release()
    print(f"Saved {saved} frames to {out.resolve()}")
    print("Manually annotate and deduplicate these frames before adding them to any training split.")


if __name__ == "__main__":
    main()

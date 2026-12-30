
"""Extract evenly sampled frames using the CNN training preprocessing.

This script only processes video frames. It does not detect autism or predict
behavior.
"""
import shutil
import sys
import uuid
from pathlib import Path

import cv2


FRAMES_PER_VIDEO = 8
IMAGE_SIZE = (64, 64)
JPEG_QUALITY = 90

PROJECT_DIR = Path(__file__).resolve().parent


def extract_frames(video_path):
    """Extract 8 evenly sampled, resized JPEG frames into a unique folder."""
    video_path = Path(video_path).expanduser().resolve()

    if not video_path.is_file():
        raise ValueError("The input video path does not exist or is not a file.")

    capture = cv2.VideoCapture(str(video_path))

    if not capture.isOpened():
        capture.release()
        raise ValueError("OpenCV could not open the input video.")

    output_dir = None
    try:
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

        if frame_count < FRAMES_PER_VIDEO:
            raise ValueError(
                f"The video contains only {frame_count} reported frames. "
                f"At least {FRAMES_PER_VIDEO} are required."
            )

        # Match the frame-index calculation used during CNN training.
        frame_indices = [
            round(i * (frame_count - 1) / (FRAMES_PER_VIDEO - 1))
            for i in range(FRAMES_PER_VIDEO)
        ]

        output_dir = PROJECT_DIR / "output_frames" / (
            f"{video_path.stem}_{uuid.uuid4().hex}"
        )
        output_dir.mkdir(parents=True, exist_ok=False)

        frames_saved = 0

        for output_index, frame_index in enumerate(frame_indices):
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            success, frame = capture.read()

            if not success:
                raise RuntimeError(
                    f"Could not read sampled frame at index {frame_index}."
                )

            # Match training: resize before JPEG encoding.
            frame = cv2.resize(frame, IMAGE_SIZE)

            frame_path = output_dir / f"frame_{output_index:03d}.jpg"

            if not cv2.imwrite(
                str(frame_path),
                frame,
                [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
            ):
                raise RuntimeError(f"Could not write frame to {frame_path}.")

            frames_saved += 1

        return output_dir, frame_count, frames_saved

    except Exception:
        # The extractor may fail after creating the output folder but before
        # returning its path to process_video.py. Clean partial frames here.
        if output_dir is not None:
            shutil.rmtree(output_dir, ignore_errors=True)
        raise

    finally:
        capture.release()


def main(argv):
    if len(argv) != 2:
        print("Usage: python main.py <video_path>", file=sys.stderr)
        return 2

    try:
        output_dir, total_frames, frames_saved = extract_frames(argv[1])

    except (OSError, ValueError, RuntimeError, cv2.error) as exc:
        print(f"Video frame processing failed: {exc}", file=sys.stderr)
        return 1

    print(f"Video: {Path(argv[1]).expanduser().resolve()}")
    print(f"Reported frames: {total_frames}")
    print(f"Frames extracted: {frames_saved}")
    print(f"Frame size: {IMAGE_SIZE[0]}x{IMAGE_SIZE[1]}")
    print(f"JPEG quality: {JPEG_QUALITY}")
    print(f"Output folder: {output_dir}")
    print("Frame extraction completed.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

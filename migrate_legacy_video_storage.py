"""
Move existing legacy video-library files out of public static storage.

Run from the project root:
    python migrate_legacy_video_storage.py          # dry run
    python migrate_legacy_video_storage.py --apply  # perform moves

The script never overwrites an existing destination. Resolve any reported
filename conflicts manually before enabling the protected video endpoint.
"""
import argparse
import os
import shutil
from pathlib import Path

import django


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Move files. Without this flag, only report the planned moves.",
    )
    args = parser.parse_args()

    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "textutils.settings")
    django.setup()

    from django.conf import settings
    from textutils.models import VideoFile

    source_dir = Path(settings.BASE_DIR) / "static" / "uploads"
    destination_dir = Path(settings.BASE_DIR) / "private_uploads"
    destination_dir.mkdir(parents=True, exist_ok=True)

    moved = 0
    missing = 0
    conflicts = 0

    if source_dir.exists():
        for source in sorted(source_dir.iterdir()):
            if not source.is_file():
                continue

            filename = source.name
            destination = destination_dir / filename

            if destination.exists():
                print("CONFLICT destination already exists: {}".format(filename))
                conflicts += 1
                continue

            if args.apply:
                shutil.move(str(source), str(destination))
                print("MOVED: {}".format(filename))
            else:
                print("WOULD MOVE: {}".format(filename))
            moved += 1

    # Report database rows whose media is missing from both locations.
    for video in VideoFile.objects.all().iterator():
        filename = Path(video.vpath).name
        if not filename or filename != video.vpath:
            print("SKIP invalid database filename for video id={}".format(video.id))
            conflicts += 1
            continue

        if not (destination_dir / filename).is_file() and not (source_dir / filename).is_file():
            print("MISSING database media: {}".format(filename))
            missing += 1

    print(
        "Summary: {} {} | {} missing | {} conflicts".format(
            moved,
            "moved" if args.apply else "planned",
            missing,
            conflicts,
        )
    )
    if conflicts:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

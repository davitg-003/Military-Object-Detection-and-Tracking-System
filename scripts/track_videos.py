import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


from tracker.helpers import (
    get_video_files
)

from tracker.video_processor import (
    process_video
)

from tracker.config import (
    VIDEOS_DIR
)


def main():

    video_files = get_video_files(
        VIDEOS_DIR
    )

    if not video_files:

        print(
            "No videos found"
        )

        return

    for video_path in video_files:

        process_video(
            video_path
        )

    print("Done")


if __name__ == "__main__":
    main()
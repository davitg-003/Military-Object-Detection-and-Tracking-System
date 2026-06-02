import cv2

from tracker.models import sift
from tracker.models import bf

from tracker.config import (
    MAX_CROP_HISTORY,
    SIFT_RATIO_TEST
)

from tracker.helpers import safe_crop


def extract_sift_features(image):

    if image is None:
        return None, None

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    kp, des = sift.detectAndCompute(
        gray,
        None
    )

    return kp, des


def sift_similarity(des1, des2):

    if des1 is None or des2 is None:
        return 0

    if len(des1) < 2 or len(des2) < 2:
        return 0

    matches = bf.knnMatch(
        des1,
        des2,
        k=2
    )

    good = []

    for pair in matches:

        if len(pair) < 2:
            continue

        m, n = pair

        if (
            m.distance
            < SIFT_RATIO_TEST * n.distance
        ):
            good.append(m)

    return len(good)


def update_track_crop_history(
    track,
    frame
):

    crop = safe_crop(
        frame,
        track["bbox"]
    )

    if crop is None:
        return

    _, des = extract_sift_features(crop)

    track["crop_history"].append({
        "crop": crop,
        "des": des
    })

    if (
        len(track["crop_history"])
        > MAX_CROP_HISTORY
    ):
        track["crop_history"].pop(0)


def compare_with_track_history(
    det_crop,
    lost_track
):

    _, det_des = extract_sift_features(
        det_crop
    )

    if det_des is None:
        return 0

    best_matches = 0

    for item in lost_track["crop_history"]:

        score = sift_similarity(
            det_des,
            item["des"]
        )

        if score > best_matches:
            best_matches = score

    return best_matches
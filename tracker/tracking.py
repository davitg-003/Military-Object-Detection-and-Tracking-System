from tracker.models import (
    model,
    params,
    class_names
)

from tracker.config import (
    RECHECK_MARGIN,
    RECHECK_CONF,
    RECHECK_FRAMES,
    HIGHLIGHT_FRAMES
)

from tracker.helpers import (
    safe_crop,
    box_center
)

from tracker.kalman import (
    create_kalman_filter,
    kalman_correct_and_predict
)

from tracker.sift_reid import (
    update_track_crop_history
)

import cv2


def create_nano_tracker(
    frame,
    bbox
):

    tracker = cv2.TrackerNano_create(
        params
    )

    tracker.init(
        frame,
        bbox
    )

    return tracker


def crop_with_margin(
    frame,
    bbox,
    margin=20
):

    x, y, w, h = bbox

    h_img, w_img = frame.shape[:2]

    x1 = max(
        0,
        x - margin
    )

    y1 = max(
        0,
        y - margin
    )

    x2 = min(
        w_img,
        x + w + margin
    )

    y2 = min(
        h_img,
        y + h + margin
    )

    return frame[y1:y2, x1:x2]


def recheck_object(
    frame,
    bbox,
    expected_cls
):

    crop = crop_with_margin(
        frame,
        bbox,
        RECHECK_MARGIN
    )

    if crop.size == 0:
        return False

    results = model(
        crop,
        conf=RECHECK_CONF,
        verbose=False
    )

    if len(results) == 0:
        return False

    boxes = results[0].boxes

    if boxes is None:
        return False

    if len(boxes) == 0:
        return False

    best_conf = 0.0
    best_cls = -1

    for b in boxes:

        cls_id = int(
            b.cls[0].item()
        )

        conf = float(
            b.conf[0].item()
        )

        if conf > best_conf:
            best_conf = conf
            best_cls = cls_id

    return best_cls == expected_cls


def make_track(
    track_id,
    frame,
    det_bbox,
    cls_id,
    conf
):

    x, y, w, h = det_bbox

    cx, cy = box_center(
        det_bbox
    )

    track = {

        "id": track_id,

        "tracker": create_nano_tracker(
            frame,
            det_bbox
        ),

        "bbox": det_bbox,

        "label": f"{class_names[cls_id]} {conf:.2f}",

        "cls_id": cls_id,

        "conf": conf,

        "score": 1.0,

        "missed": 0,

        "yolo_missed": 0,

        "kalman": create_kalman_filter(
            cx,
            cy,
            w,
            h
        ),

        "center": (
            int(cx),
            int(cy)
        ),

        "pred_center": (
            int(cx),
            int(cy)
        ),

        "highlight_type": "new",

        "highlight_timer": HIGHLIGHT_FRAMES,

        "recheck_counter": RECHECK_FRAMES,

        "verified": False,

        "crop_history": []
    }

    kalman_correct_and_predict(
        track,
        det_bbox
    )

    update_track_crop_history(
        track,
        frame
    )

    return track
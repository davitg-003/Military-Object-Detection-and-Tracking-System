import os
import math

from tracker.config import VIDEO_EXTS
from tracker.models import class_names


def xyxy_to_xywh(x1, y1, x2, y2):

    x = int(round(x1))
    y = int(round(y1))

    w = int(round(x2 - x1))
    h = int(round(y2 - y1))

    if w <= 1 or h <= 1:
        return None

    return (x, y, w, h)


def xywh_to_xyxy(box):

    x, y, w, h = box

    return (
        x,
        y,
        x + w,
        y + h
    )


def box_center(box):

    x, y, w, h = box

    return (
        x + w / 2.0,
        y + h / 2.0
    )


def center_distance(boxA, boxB):

    ax, ay = box_center(boxA)

    bx, by = box_center(boxB)

    return math.hypot(
        ax - bx,
        ay - by
    )


def box_area(box):

    x, y, w, h = box

    return max(0, w) * max(0, h)


def iou_xywh(boxA, boxB):

    ax1, ay1, ax2, ay2 = xywh_to_xyxy(boxA)

    bx1, by1, bx2, by2 = xywh_to_xyxy(boxB)

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)

    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(
        0,
        inter_x2 - inter_x1
    )

    inter_h = max(
        0,
        inter_y2 - inter_y1
    )

    inter_area = inter_w * inter_h

    areaA = max(
        0,
        ax2 - ax1
    ) * max(
        0,
        ay2 - ay1
    )

    areaB = max(
        0,
        bx2 - bx1
    ) * max(
        0,
        by2 - by1
    )

    union = (
        areaA
        + areaB
        - inter_area
    )

    if union <= 0:
        return 0.0

    return inter_area / union


def get_video_files(folder):

    files = []

    for name in sorted(os.listdir(folder)):

        path = os.path.join(
            folder,
            name
        )

        if (
            os.path.isfile(path)
            and os.path.splitext(name)[1]
            in VIDEO_EXTS
        ):
            files.append(path)

    return files


def safe_crop(frame, bbox):

    x, y, w, h = bbox

    h_img, w_img = frame.shape[:2]

    x1 = max(0, x)
    y1 = max(0, y)

    x2 = min(w_img, x + w)
    y2 = min(h_img, y + h)

    if x2 <= x1 or y2 <= y1:
        return None

    crop = frame[y1:y2, x1:x2]

    if crop.size == 0:
        return None

    return crop


def get_yolo_label(cls_id, conf):

    return (
        f"{class_names[cls_id]} "
        f"YOLO:{conf:.2f}"
    )


def get_track_label(track):

    return (
        f"{class_names[track['cls_id']]} "
        f"ID:{track['id']} "
        f"TS:{track['score']:.2f}"
    )
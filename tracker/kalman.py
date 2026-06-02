import cv2
import numpy as np

from tracker.helpers import box_center
from tracker.config import KALMAN_ARROW_COLOR


def create_kalman_filter(cx, cy, w, h):

    kf = cv2.KalmanFilter(8, 4)

    dt = 1.0

    kf.transitionMatrix = np.array([
        [1,0,0,0,dt,0,0,0],
        [0,1,0,0,0,dt,0,0],
        [0,0,1,0,0,0,dt,0],
        [0,0,0,1,0,0,0,dt],
        [0,0,0,0,1,0,0,0],
        [0,0,0,0,0,1,0,0],
        [0,0,0,0,0,0,1,0],
        [0,0,0,0,0,0,0,1]
    ], dtype=np.float32)

    kf.measurementMatrix = np.array([
        [1,0,0,0,0,0,0,0],
        [0,1,0,0,0,0,0,0],
        [0,0,1,0,0,0,0,0],
        [0,0,0,1,0,0,0,0]
    ], dtype=np.float32)

    kf.processNoiseCov = np.eye(
        8,
        dtype=np.float32
    ) * 1e-2

    kf.measurementNoiseCov = np.eye(
        4,
        dtype=np.float32
    ) * 1e-1

    kf.errorCovPost = np.eye(
        8,
        dtype=np.float32
    )

    kf.statePost = np.array([
        [cx],
        [cy],
        [w],
        [h],
        [0],
        [0],
        [0],
        [0]
    ], dtype=np.float32)

    return kf


def kalman_correct_and_predict(
    track,
    bbox
):

    x, y, w, h = bbox

    cx, cy = box_center(bbox)

    measurement = np.array([
        [np.float32(cx)],
        [np.float32(cy)],
        [np.float32(w)],
        [np.float32(h)]
    ])

    track["kalman"].correct(
        measurement
    )

    pred = track["kalman"].predict()

    track["center"] = (
        int(cx),
        int(cy)
    )

    track["pred_center"] = (
        int(pred[0][0]),
        int(pred[1][0])
    )


def draw_kalman_arrow(
    image,
    track,
    scale=5.0
):

    if "center" not in track:
        return

    if "pred_center" not in track:
        return

    cx, cy = track["center"]

    px, py = track["pred_center"]

    dx = px - cx
    dy = py - cy

    end_point = (
        int(cx + dx * scale),
        int(cy + dy * scale)
    )

    cv2.circle(
        image,
        (cx, cy),
        3,
        KALMAN_ARROW_COLOR,
        -1
    )

    cv2.arrowedLine(
        image,
        (cx, cy),
        end_point,
        KALMAN_ARROW_COLOR,
        2,
        tipLength=0.25
    )
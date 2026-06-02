import os
import cv2

from ultralytics import YOLO

from tracker.config import *

if not os.path.exists(BACKBONE):
    raise FileNotFoundError(BACKBONE)

if not os.path.exists(HEAD):
    raise FileNotFoundError(HEAD)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

model = YOLO(YOLO_MODEL)

class_names = model.names

params = cv2.TrackerNano_Params()

params.backbone = BACKBONE
params.neckhead = HEAD

sift = cv2.SIFT_create()

bf = cv2.BFMatcher(
    cv2.NORM_L2,
    crossCheck=False
)
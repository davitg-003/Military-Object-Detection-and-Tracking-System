import os
import cv2

from ultralytics import YOLO

MODEL_PATH = "models/best.pt"

INPUT_DIR = "images"

OUTPUT_DIR = "image_results"

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

model = YOLO(
    MODEL_PATH
)

for file in os.listdir(
    INPUT_DIR
):

    path = os.path.join(
        INPUT_DIR,
        file
    )

    image = cv2.imread(
        path
    )

    if image is None:
        continue

    results = model(
        image,
        conf=0.5
    )

    plotted = results[0].plot()

    save_path = os.path.join(
        OUTPUT_DIR,
        file
    )

    cv2.imwrite(
        save_path,
        plotted
    )

    print(
        "Saved:",
        save_path
    )
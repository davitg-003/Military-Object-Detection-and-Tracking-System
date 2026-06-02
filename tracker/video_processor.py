import os
import cv2

from tracker.config import *

from tracker.models import model

from tracker.helpers import (
    xyxy_to_xywh,
    iou_xywh,
    center_distance,
    box_area,
    safe_crop,
    get_yolo_label,
    get_track_label
)

from tracker.kalman import (
    kalman_correct_and_predict,
    draw_kalman_arrow
)

from tracker.sift_reid import (
    update_track_crop_history,
    compare_with_track_history
)

from tracker.tracking import (
    create_nano_tracker,
    recheck_object,
    make_track
)


def process_video(video_path):

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        return

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        fps = 25.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    video_name = os.path.basename(video_path)

    stem, _ = os.path.splitext(video_name)

    output_path = os.path.join(
        OUTPUT_DIR,
        f"{stem}_tracked.mp4"
    )

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        output_path,
        fourcc,
        fps,
        (width, height)
    )

    tracks = []

    lost_tracks = []

    next_track_id = 1

    frame_id = 0

    print(f"Processing: {video_name}")

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        frame_id += 1

        display = frame.copy()

        current_yolo_draws = []

        alive_tracks = []

        for tr in tracks:

            success, tbbox = tr["tracker"].update(frame)

            remove_track = False

            if success:

                tbbox = tuple(
                    int(v)
                    for v in tbbox
                )

                score = float(
                    tr["tracker"].getTrackingScore()
                )

                tr["bbox"] = tbbox

                tr["score"] = score

                update_track_crop_history(
                    tr,
                    frame
                )

                kalman_correct_and_predict(
                    tr,
                    tbbox
                )

                if (
                    score >= TRACK_SCORE_THRESH
                    and box_area(tbbox)
                    >= MIN_BOX_AREA
                ):
                    tr["missed"] = 0

                else:
                    tr["missed"] += 1

                if tr["recheck_counter"] > 0:

                    ok = recheck_object(
                        frame,
                        tbbox,
                        tr["cls_id"]
                    )

                    if ok:
                        tr["verified"] = True

                    tr["recheck_counter"] -= 1

            else:

                tr["missed"] += 1

            if tr["missed"] > MAX_MISSED_FRAMES:
                remove_track = True

            if remove_track:

                lost_tracks.append({

                    "id": tr["id"],

                    "bbox": tr["bbox"],

                    "label": tr["label"],

                    "cls_id": tr["cls_id"],

                    "ttl": LOST_TTL,

                    "crop_history":
                        tr["crop_history"]
                })

                continue

            alive_tracks.append(tr)

        tracks = alive_tracks

        new_lost = []

        for lt in lost_tracks:

            lt["ttl"] -= 1

            if lt["ttl"] > 0:
                new_lost.append(lt)

        lost_tracks = new_lost

        if (
            frame_id % DETECT_EVERY == 0
            or len(tracks) == 0
        ):

            results = model(
                frame,
                conf=CONF,
                verbose=False
            )

            detections = []

            if len(results) > 0:

                boxes = results[0].boxes

                if boxes is not None:

                    for b in boxes:

                        cls_id = int(
                            b.cls[0].item()
                        )

                        conf = float(
                            b.conf[0].item()
                        )

                        if (
                            cls_id
                            not in TARGET_CLASSES
                        ):
                            continue

                        x1, y1, x2, y2 = map(
                            float,
                            b.xyxy[0].tolist()
                        )

                        bbox = xyxy_to_xywh(
                            x1,
                            y1,
                            x2,
                            y2
                        )

                        if bbox is None:
                            continue

                        detections.append({
                            "bbox": bbox,
                            "conf": conf,
                            "cls_id": cls_id
                        })

                        current_yolo_draws.append({
                            "bbox": bbox,
                            "conf": conf,
                            "cls_id": cls_id
                        })

            candidates = []

            for ti, tr in enumerate(tracks):

                for di, det in enumerate(
                    detections
                ):

                    if (
                        tr["cls_id"]
                        != det["cls_id"]
                    ):
                        continue

                    iou = iou_xywh(
                        tr["bbox"],
                        det["bbox"]
                    )

                    dist = center_distance(
                        tr["bbox"],
                        det["bbox"]
                    )

                    if (
                        iou >= MATCH_IOU_THRESH
                        or dist <= CENTER_DIST_THRESH
                    ):

                        score = (
                            iou
                            - 0.001 * dist
                        )

                        candidates.append(
                            (
                                score,
                                ti,
                                di
                            )
                        )

            candidates.sort(
                reverse=True,
                key=lambda x: x[0]
            )

            used_tracks = set()
            used_dets = set()

            for _, ti, di in candidates:

                if ti in used_tracks:
                    continue

                if di in used_dets:
                    continue

                tr = tracks[ti]

                det = detections[di]

                tr["tracker"] = (
                    create_nano_tracker(
                        frame,
                        det["bbox"]
                    )
                )

                tr["bbox"] = det["bbox"]

                tr["conf"] = det["conf"]

                tr["score"] = 1.0

                tr["missed"] = 0

                tr["yolo_missed"] = 0

                kalman_correct_and_predict(
                    tr,
                    det["bbox"]
                )

                used_tracks.add(ti)

                used_dets.add(di)

            still_active = []

            for ti, tr in enumerate(tracks):

                if ti in used_tracks:

                    still_active.append(tr)

                    continue

                tr["yolo_missed"] += 1

                if (
                    tr["yolo_missed"]
                    > MAX_YOLO_MISSED
                ):

                    lost_tracks.append({

                        "id": tr["id"],

                        "bbox": tr["bbox"],

                        "label": tr["label"],

                        "cls_id": tr["cls_id"],

                        "ttl": LOST_TTL,

                        "crop_history":
                            tr["crop_history"]
                    })

                else:

                    still_active.append(tr)

            tracks = still_active

            remaining_dets = []

            for di, det in enumerate(
                detections
            ):

                if di not in used_dets:
                    remaining_dets.append(det)

            restored_lost_indices = set()

            for det in remaining_dets:

                det_crop = safe_crop(
                    frame,
                    det["bbox"]
                )

                best_idx = -1

                best_score = -1e9

                for li, lt in enumerate(
                    lost_tracks
                ):

                    if (
                        li
                        in restored_lost_indices
                    ):
                        continue

                    if (
                        lt["cls_id"]
                        != det["cls_id"]
                    ):
                        continue

                    iou = iou_xywh(
                        lt["bbox"],
                        det["bbox"]
                    )

                    dist = center_distance(
                        lt["bbox"],
                        det["bbox"]
                    )

                    sift_score = 0

                    if (
                        SIFT_REID_ENABLE
                        and det_crop is not None
                    ):
                        sift_score = (
                            compare_with_track_history(
                                det_crop,
                                lt
                            )
                        )

                    score = (
                        iou * 50
                        - dist * 0.05
                        + sift_score * 2.0
                    )

                    valid = False

                    if (
                        sift_score
                        >= SIFT_MIN_MATCHES
                    ):
                        valid = True

                    elif (
                        iou >= REID_IOU_THRESH
                        or dist
                        <= REID_CENTER_DIST_THRESH
                    ):
                        valid = True

                    if (
                        valid
                        and score > best_score
                    ):
                        best_score = score
                        best_idx = li

                if best_idx != -1:

                    lt = lost_tracks[best_idx]

                    restored_track = make_track(
                        lt["id"],
                        frame,
                        det["bbox"],
                        det["cls_id"],
                        det["conf"]
                    )

                    restored_track[
                        "highlight_type"
                    ] = "restored"

                    restored_track[
                        "highlight_timer"
                    ] = HIGHLIGHT_FRAMES

                    tracks.append(
                        restored_track
                    )

                    restored_lost_indices.add(
                        best_idx
                    )

                else:

                    new_track = make_track(
                        next_track_id,
                        frame,
                        det["bbox"],
                        det["cls_id"],
                        det["conf"]
                    )

                    tracks.append(
                        new_track
                    )

                    next_track_id += 1

            lost_tracks = [

                lt

                for li, lt in enumerate(
                    lost_tracks
                )

                if li not in restored_lost_indices
            ]

        for det in current_yolo_draws:

            x, y, w, h = det["bbox"]

            cv2.rectangle(
                display,
                (x, y),
                (x + w, y + h),
                YOLO_BOX_COLOR,
                2
            )

            cv2.putText(
                display,
                get_yolo_label(
                    det["cls_id"],
                    det["conf"]
                ),
                (x, max(25, y - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                YOLO_BOX_COLOR,
                2
            )

        for tr in tracks:

            if tr["missed"] > 0:
                continue

            x, y, w, h = tr["bbox"]

            color = TRACK_BOX_COLOR

            if tr["highlight_timer"] > 0:

                if (
                    tr["highlight_type"]
                    == "new"
                ):
                    color = NEW_TRACK_COLOR

                elif (
                    tr["highlight_type"]
                    == "restored"
                ):
                    color = RESTORED_TRACK_COLOR

                tr["highlight_timer"] -= 1

            cv2.rectangle(
                display,
                (x, y),
                (x + w, y + h),
                color,
                2
            )

            text = get_track_label(tr)

            if tr["verified"]:
                text += " VERIFIED"

            cv2.putText(
                display,
                text,
                (x, max(25, y - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                color,
                2
            )

            draw_kalman_arrow(
                display,
                tr
            )

        cv2.putText(
            display,
            f"frame={frame_id} active={len(tracks)} lost={len(lost_tracks)}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            INFO_COLOR,
            2
        )

        writer.write(display)

    cap.release()

    writer.release()

    print(
        f"Saved: {output_path}"
    )
from __future__ import annotations

import csv
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from ultralytics import YOLO

_MODEL = None
VEHICLE_NAMES = {"car", "motorcycle", "bus", "truck", "van", "rickshaw", "auto", "bike", "htv"}


def load_model() -> YOLO:
    global _MODEL
    if _MODEL is None:
        _MODEL = YOLO(os.getenv("PAKISTAN_VEHICLE_WEIGHTS") or "yolov8n.pt")
    return _MODEL


def estimate_colour(crop: np.ndarray) -> tuple[str, float]:
    """Simple HSV body-colour estimate. Score is heuristic, not calibrated."""
    if crop is None or crop.size == 0:
        return "Unknown", 0.0
    height, width = crop.shape[:2]
    roi = crop[int(height * 0.30):int(height * 0.88), int(width * 0.12):int(width * 0.88)]
    if roi.size == 0:
        roi = crop
    hsv = cv2.cvtColor(cv2.resize(roi, (96, 64)), cv2.COLOR_BGR2HSV)
    hue, saturation, value = [channel.reshape(-1) for channel in cv2.split(hsv)]
    mask = (value > 35) & (value < 245)
    if int(mask.sum()) < 80:
        return "Unknown", 0.0
    h = float(np.median(hue[mask]))
    s = float(np.median(saturation[mask]))
    v = float(np.median(value[mask]))
    if s < 34:
        label = "White" if v > 190 else "Silver" if v > 125 else "Grey" if v > 75 else "Black"
    elif h < 8 or h >= 170:
        label = "Red"
    elif h < 22:
        label = "Orange"
    elif h < 38:
        label = "Yellow"
    elif h < 85:
        label = "Green"
    elif h < 135:
        label = "Blue"
    else:
        label = "Purple"
    score = min(0.82, max(0.25, 0.35 + abs(s - 34) / 180))
    return label, round(score, 2)


def analyze_video(source: Path, output_dir: Path, job_id: str, conf: float = 0.35, sample_every: int = 3) -> dict[str, Any]:
    model = load_model()
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise ValueError("Video could not be decoded")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= 0 or height <= 0:
        cap.release()
        raise ValueError("Video has invalid dimensions")
    output_dir.mkdir(parents=True, exist_ok=True)
    annotated = output_dir / f"{job_id}_annotated.mp4"
    writer = cv2.VideoWriter(str(annotated), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    tracks: dict[str, dict[str, Any]] = {}
    frame_index = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rendered = frame
            if frame_index % sample_every == 0:
                result = model.track(frame, persist=True, tracker="bytetrack.yaml", conf=conf, verbose=False)[0]
                rendered = result.plot()
                if result.boxes is not None:
                    boxes = result.boxes
                    for index in range(len(boxes)):
                        class_id = int(boxes.cls[index].item())
                        label = str(result.names.get(class_id, class_id)).lower()
                        if label not in VEHICLE_NAMES:
                            continue
                        x1, y1, x2, y2 = boxes.xyxy[index].cpu().numpy().astype(int).tolist()
                        x1, y1 = max(0, x1), max(0, y1)
                        x2, y2 = min(width, x2), min(height, y2)
                        if x2 <= x1 or y2 <= y1:
                            continue
                        track_id = int(boxes.id[index].item()) if boxes.id is not None else frame_index * 10000 + index
                        key = str(track_id)
                        colour, colour_score = estimate_colour(frame[y1:y2, x1:x2])
                        item = tracks.setdefault(key, {"track_id": track_id, "types": [], "colours": [], "colour_scores": [], "first_frame": frame_index, "last_frame": frame_index, "frames_seen": 0, "max_detector_confidence": 0.0})
                        item["types"].append(label)
                        if colour != "Unknown":
                            item["colours"].append(colour)
                            item["colour_scores"].append(colour_score)
                        item["last_frame"] = frame_index
                        item["frames_seen"] += 1
                        item["max_detector_confidence"] = max(item["max_detector_confidence"], float(boxes.conf[index].item()))
            writer.write(rendered)
            frame_index += 1
    finally:
        cap.release()
        writer.release()
    vehicles = []
    for item in tracks.values():
        type_votes = Counter(item.pop("types"))
        colour_votes = Counter(item.pop("colours"))
        scores = item.pop("colour_scores")
        item["type"] = type_votes.most_common(1)[0][0] if type_votes else "Unknown"
        item["colour"] = colour_votes.most_common(1)[0][0] if colour_votes else "Unknown"
        item["colour_confidence"] = round(float(np.mean(scores)), 2) if scores else 0.0
        item["make"] = "Unknown"
        item["model"] = "Unknown"
        item["make_model_status"] = "classifier_not_configured"
        item["max_detector_confidence"] = round(item["max_detector_confidence"], 3)
        vehicles.append(item)
    vehicles.sort(key=lambda row: row["track_id"])
    json_path = output_dir / f"{job_id}_results.json"
    csv_path = output_dir / f"{job_id}_results.csv"
    by_type = Counter(row["type"] for row in vehicles)
    payload = {"job_id": job_id, "video": {"frames": frame_index, "fps": round(fps, 2), "width": width, "height": height, "duration_seconds": round(frame_index / fps, 2)}, "summary": {"unique_vehicles": len(vehicles), "by_type": dict(by_type)}, "vehicles": vehicles, "model_notes": ["Default COCO checkpoint detects car, motorcycle, bus and truck.", "Pakistani rickshaw/van coverage requires a compatible local detector checkpoint.", "Make/model classifier is not configured; unknown values are intentional.", "Colour values are heuristic estimates and need local validation."]}
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    fields = ["track_id", "type", "colour", "make", "model", "frames_seen", "max_detector_confidence"]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        output = csv.DictWriter(handle, fieldnames=fields)
        output.writeheader()
        output.writerows([{field: row.get(field, "") for field in fields} for row in vehicles])
    payload["artifacts"] = {"annotated_video": f"/outputs/{annotated.name}", "json": f"/outputs/{json_path.name}", "csv": f"/outputs/{csv_path.name}"}
    return payload

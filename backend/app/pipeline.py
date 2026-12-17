from __future__ import annotations

import csv
import json
import os
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np

_DETECTOR = None
_CLASSIFIER = None
_PAKISTANI_DETECTOR = False
PAKISTANI_WEIGHTS_URL = "https://huggingface.co/Murtazakhanpro/object-detections-model/resolve/main/Pakistani_Trafic_V2.pt"
VEHICLE_NAMES = {"car", "cars", "motorcycle", "motorcycles", "motorbike", "bike", "bikes", "bus", "buses", "truck", "trucks", "van", "vans", "rickshaw", "rickshaws", "auto", "auto-rickshaw", "chingchi", "three-wheeler", "3-wheeler", "htv", "ltv", "bicycle", "scooter", "pickup"}
NON_VEHICLE_NAMES = {"person", "pedestrian", "pedestrians", "human", "people"}


def load_detector():
    from ultralytics import YOLO
    global _DETECTOR, _PAKISTANI_DETECTOR
    if _DETECTOR is not None:
        return _DETECTOR
    configured = os.getenv("PAKISTAN_VEHICLE_WEIGHTS", "").strip()
    if configured:
        _DETECTOR = YOLO(configured)
        _PAKISTANI_DETECTOR = True
        return _DETECTOR
    model_dir = Path(os.getenv("MODEL_DIR", Path(__file__).resolve().parents[1] / "models"))
    model_dir.mkdir(parents=True, exist_ok=True)
    local_weights = model_dir / "Pakistani_Trafic_V2.pt"
    if not local_weights.exists():
        try:
            request = urllib.request.Request(PAKISTANI_WEIGHTS_URL, headers={"User-Agent": "PakistaniVehicleAI/0.1"})
            with urllib.request.urlopen(request, timeout=90) as response, local_weights.open("wb") as target:
                while chunk := response.read(1024 * 1024):
                    target.write(chunk)
        except Exception:
            local_weights.unlink(missing_ok=True)
    if local_weights.exists() and local_weights.stat().st_size > 1_000_000:
        _DETECTOR = YOLO(str(local_weights))
        _PAKISTANI_DETECTOR = True
    else:
        _DETECTOR = YOLO("yolov8n.pt")
        _PAKISTANI_DETECTOR = False
    return _DETECTOR


def load_classifier():
    from ultralytics import YOLO
    global _CLASSIFIER
    weights = os.getenv("PAKISTAN_MAKE_MODEL_WEIGHTS", "").strip()
    if not weights:
        return None
    if _CLASSIFIER is None:
        _CLASSIFIER = YOLO(weights)
    return _CLASSIFIER


def normalise_type(label: str) -> str:
    value = label.lower().replace("_", "-").strip()
    aliases = {"cars": "car", "motorcycles": "motorcycle", "bikes": "motorcycle", "motorbike": "motorcycle", "buses": "bus", "trucks": "truck", "vans": "van", "rickshaws": "rickshaw", "auto-rickshaw": "rickshaw", "three-wheeler": "rickshaw", "3-wheeler": "rickshaw", "chingchi": "rickshaw", "htv": "truck", "ltv": "van", "pickup": "truck", "bicycle": "bicycle", "scooter": "motorcycle"}
    return aliases.get(value, value)


def estimate_colour(crop: np.ndarray) -> tuple[str, float]:
    """HSV body-colour estimate; returned score is heuristic, not calibrated."""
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
    h = float(np.median(hue[mask])); s = float(np.median(saturation[mask])); v = float(np.median(value[mask]))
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


def classify_car(crop: np.ndarray) -> tuple[str, float]:
    classifier = load_classifier()
    if classifier is None or crop is None or crop.size == 0:
        return "Unknown", 0.0
    prediction = classifier.predict(crop, verbose=False)[0]
    if prediction.probs is None:
        return "Unknown", 0.0
    index = int(prediction.probs.top1)
    confidence = float(prediction.probs.top1conf.item())
    label = str(prediction.names.get(index, "Unknown")).replace("_", " ").replace("-", " ").strip()
    threshold = float(os.getenv("MAKE_MODEL_MIN_CONFIDENCE", "0.55"))
    if confidence < threshold or label.lower() == "unknown":
        return "Unknown", round(confidence, 3)
    return label, round(confidence, 3)


def analyze_video(source: Path, output_dir: Path, job_id: str, conf: float = 0.35, sample_every: int = 3) -> dict[str, Any]:
    model = load_detector(); classifier = load_classifier()
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened(): raise ValueError("Video could not be decoded")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= 0 or height <= 0:
        cap.release(); raise ValueError("Video has invalid dimensions")
    output_dir.mkdir(parents=True, exist_ok=True)
    annotated = output_dir / f"{job_id}_annotated.mp4"
    writer = cv2.VideoWriter(str(annotated), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        cap.release(); raise ValueError("Could not create annotated video writer")
    tracks: dict[str, dict[str, Any]] = {}; frame_index = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok: break
            result = model.track(frame, persist=True, tracker="bytetrack.yaml", conf=conf, verbose=False)[0]
            rendered = result.plot()
            if frame_index % sample_every == 0 and result.boxes is not None:
                boxes = result.boxes
                for index in range(len(boxes)):
                    class_id = int(boxes.cls[index].item())
                    raw_label = str(result.names.get(class_id, class_id)).lower().replace("_", "-")
                    if raw_label in NON_VEHICLE_NAMES: continue
                    if not _PAKISTANI_DETECTOR and raw_label not in VEHICLE_NAMES: continue
                    label = normalise_type(raw_label)
                    x1, y1, x2, y2 = boxes.xyxy[index].cpu().numpy().astype(int).tolist()
                    x1, y1 = max(0, x1), max(0, y1); x2, y2 = min(width, x2), min(height, y2)
                    if x2 <= x1 or y2 <= y1: continue
                    track_id = int(boxes.id[index].item()) if boxes.id is not None else frame_index * 10000 + index
                    key = str(track_id); crop = frame[y1:y2, x1:x2]
                    colour, colour_score = estimate_colour(crop)
                    model_label, model_score = classify_car(crop) if classifier is not None and label == "car" else ("Unknown", 0.0)
                    item = tracks.setdefault(key, {"track_id": track_id, "types": [], "colour_predictions": [], "model_predictions": [], "first_frame": frame_index, "last_frame": frame_index, "frames_seen": 0, "max_detector_confidence": 0.0})
                    item["types"].append(label)
                    if colour != "Unknown": item["colour_predictions"].append((colour, colour_score))
                    if model_label != "Unknown": item["model_predictions"].append((model_label, model_score))
                    item["last_frame"] = frame_index; item["frames_seen"] += 1
                    item["max_detector_confidence"] = max(item["max_detector_confidence"], float(boxes.conf[index].item()))
            writer.write(rendered); frame_index += 1
    finally:
        cap.release(); writer.release()
    vehicles = []
    for item in tracks.values():
        type_votes = Counter(item.pop("types"))
        colour_predictions = item.pop("colour_predictions")
        model_predictions = item.pop("model_predictions")
        colour_votes = Counter(label for label, _ in colour_predictions)
        model_votes = Counter(label for label, _ in model_predictions)
        item["type"] = type_votes.most_common(1)[0][0] if type_votes else "Unknown"
        item["colour"] = colour_votes.most_common(1)[0][0] if colour_votes else "Unknown"
        item["colour_confidence"] = round(float(np.mean([score for label, score in colour_predictions if label == item["colour"]])), 2) if colour_predictions and item["colour"] != "Unknown" else 0.0
        item["type_confidence"] = round(type_votes.most_common(1)[0][1] / max(sum(type_votes.values()), 1), 3) if type_votes else 0.0
        chosen = model_votes.most_common(1)[0][0] if model_votes else "Unknown"
        item["make_model"] = chosen
        item["make"] = chosen.split(" ")[0] if chosen != "Unknown" else "Unknown"
        item["model"] = " ".join(chosen.split(" ")[1:]) if chosen != "Unknown" else "Unknown"
        item["make_model_confidence"] = round(float(np.mean([score for label, score in model_predictions if label == chosen])), 3) if model_predictions and chosen != "Unknown" else 0.0
        item["make_model_status"] = "classifier" if chosen != "Unknown" else "unknown_or_classifier_not_configured"
        item["max_detector_confidence"] = round(item["max_detector_confidence"], 3)
        vehicles.append(item)
    vehicles.sort(key=lambda row: row["track_id"])
    json_path = output_dir / f"{job_id}_results.json"; csv_path = output_dir / f"{job_id}_results.csv"
    by_type = Counter(row["type"] for row in vehicles)
    detector_name = "Pakistani Traffic YOLO checkpoint" if _PAKISTANI_DETECTOR else "YOLOv8n COCO fallback"
    payload = {"job_id": job_id, "video": {"frames": frame_index, "fps": round(fps, 2), "width": width, "height": height, "duration_seconds": round(frame_index / fps, 2)}, "summary": {"unique_vehicles": len(vehicles), "by_type": dict(by_type)}, "vehicles": vehicles, "model_notes": ["Detector: " + detector_name, "Make/model classifier: " + ("configured" if classifier is not None else "not configured"), "PakVehicle-Net dataset is CC BY-NC 4.0; verify usage rights before training or commercial use.", "Colour is a heuristic estimate, not a calibrated probability."]}
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    fields = ["track_id", "type", "type_confidence", "colour", "colour_confidence", "make", "model", "make_model_confidence", "frames_seen", "max_detector_confidence"]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        output = csv.DictWriter(handle, fieldnames=fields); output.writeheader()
        output.writerows([{field: row.get(field, "") for field in fields} for row in vehicles])
    payload["artifacts"] = {"annotated_video": f"/outputs/{annotated.name}", "json": f"/outputs/{json_path.name}", "csv": f"/outputs/{csv_path.name}"}
    return payload

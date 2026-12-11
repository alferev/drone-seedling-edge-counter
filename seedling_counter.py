import argparse
import csv
from datetime import datetime
import json
import os
import re
import time
import cv2
import numpy as np
import psutil
from ultralytics import YOLO

# --- ПАРАМЕТРЫ ЗАПУСКА (поддержка флага --headless для Jetson) ---
parser = argparse.ArgumentParser(
    description="Drone Seedling Edge Counter (v3 Optimized)"
)
parser.add_argument(
    "--headless",
    action="store_true",
    help="Отключить вывод окна cv2.imshow (для автономного полета на Jetson)",
)
parser.add_argument(
    "--stride",
    type=int,
    default=2,
    help="Обрабатывать каждый N-й кадр (по умолчанию 2)",
)
args = parser.parse_args()

# --- НАСТРОЙКИ ---
MODEL_PATH = (
    "seedling_best.onnx"
    if os.path.exists("seedling_best.onnx")
    else "best.pt"
)
VIDEO_SOURCE = (
    "seedlings_test.mp4" if os.path.exists("seedlings_test.mp4") else 0
)
SRT_SOURCE = "seedlings_test.srt"

CROP_TOP_RATIO = 0.25
CROP_BOTTOM_RATIO = 0.75
CONF_THRESHOLD = 0.45
VID_STRIDE = max(1, args.stride)  # Пропуск кадров (2 = обработка каждого 2-го кадра)


def parse_drone_srt(srt_path):
  """Парсер GPS-координат и высоты из .SRT субтитров дрона."""
  gps_by_frame = {}
  if not os.path.exists(srt_path):
    return gps_by_frame

  with open(srt_path, "r", encoding="utf-8", errors="ignore") as f:
    content = f.read()

  blocks = re.split(r"\n\s*\n", content.strip())
  for idx, block in enumerate(blocks, start=1):
    lat_match = re.search(
        r"\[latitude\s*:\s*([+-]?\d+\.\d+)\]", block, re.IGNORECASE
    )
    lon_match = re.search(
        r"\[longitude\s*:\s*([+-]?\d+\.\d+)\]", block, re.IGNORECASE
    )
    alt_match = re.search(
        r"\[(?:rel_alt|altitude)\s*:\s*([+-]?\d+\.\d+)", block, re.IGNORECASE
    )
    if lat_match and lon_match:
      gps_by_frame[idx] = {
          "lat": float(lat_match.group(1)),
          "lon": float(lon_match.group(1)),
          "alt": float(alt_match.group(1)) if alt_match else 0.0,
      }
  return gps_by_frame


def calculate_exg_status(crop_bgr):
  """Оценка состояния саженца по индексу Excess Green (2G - R - B)."""
  if crop_bgr.size == 0:
    return 0.0, "Unknown"
  b, g, r = cv2.split(crop_bgr.astype(np.float32))
  exg = np.mean(2 * g - r - b)
  status = "Healthy" if exg > 18.0 else "Stressed"
  return round(float(exg), 1), status


# Инициализация
model = YOLO(MODEL_PATH, task="detect")
cap = cv2.VideoCapture(VIDEO_SOURCE)
gps_telemetry = parse_drone_srt(SRT_SOURCE)
has_real_gps = len(gps_telemetry) > 0

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

crop_y1 = int(height * CROP_TOP_RATIO)
crop_y2 = int(height * CROP_BOTTOM_RATIO)
LINE_Y_FULL = height // 2

counted_ids = set()
healthy_count = 0
stressed_count = 0
track_history = {}
geojson_features = []

log_file = "seedling_survey_log.csv"
with open(log_file, mode="w", newline="") as f:
  writer = csv.writer(f)
  writer.writerow([
      "Timestamp",
      "Frame",
      "Seedling_ID",
      "ExG_Score",
      "Status",
      "Latitude",
      "Longitude",
      "Rel_Alt_m",
      "GPS_Source",
  ])

frame_idx = 0
processed_frames = 0
start_stream_time = time.perf_counter()

print(
    f"Starting v3 | Model: {MODEL_PATH} | Stride: {VID_STRIDE} | Headless:"
    f" {args.headless}"
)

while cap.isOpened():
  loop_start = time.perf_counter()
  ret, frame = cap.read()
  if not ret:
    break
  frame_idx += 1

  # Пропускаем промежуточные кадры для ускорения потока (сохраняя счетчик кадров для GPS)
  if frame_idx % VID_STRIDE != 0:
    continue

  processed_frames += 1

  # 1. Вырезаем рабочую надирную полосу
  roi_frame = frame[crop_y1:crop_y2, 0:width]

  # 2. Инференс и трекинг
  results = model.track(
      roi_frame, persist=True, imgsz=1280, conf=CONF_THRESHOLD, verbose=False
  )

  # Координаты дрона
  if has_real_gps and frame_idx in gps_telemetry:
    cur_lat = gps_telemetry[frame_idx]["lat"]
    cur_lon = gps_telemetry[frame_idx]["lon"]
    cur_alt = gps_telemetry[frame_idx]["alt"]
    gps_mode = "SRT_Telemetry"
  else:
    cur_lat = round(33.553900 + frame_idx * 0.000002, 6)
    cur_lon = round(-117.213900 + frame_idx * 0.000001, 6)
    cur_alt = 15.0
    gps_mode = "Simulated"

  active_ids_in_frame = set()

  if results[0].boxes.id is not None:
    boxes = results[0].boxes.xyxy.cpu().numpy()
    ids = results[0].boxes.id.int().cpu().tolist()

    for box, obj_id in zip(boxes, ids):
      active_ids_in_frame.add(obj_id)
      x1, y1_crop, x2, y2_crop = map(int, box)
      y1 = y1_crop + crop_y1
      y2 = y2_crop + crop_y1
      cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

      crop = frame[max(0, y1) : min(height, y2), max(0, x1) : min(width, x2)]
      exg_score, status = calculate_exg_status(crop)

      prev_y = track_history.get(obj_id, cy)
      track_history[obj_id] = cy

      crossed = (prev_y < LINE_Y_FULL <= cy) or (prev_y > LINE_Y_FULL >= cy)
      if crossed and obj_id not in counted_ids:
        counted_ids.add(obj_id)
        if status == "Healthy":
          healthy_count += 1
        else:
          stressed_count += 1

        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(log_file, mode="a", newline="") as f:
          writer = csv.writer(f)
          writer.writerow([
              ts,
              frame_idx,
              obj_id,
              exg_score,
              status,
              cur_lat,
              cur_lon,
              cur_alt,
              gps_mode,
          ])

        geojson_features.append({
            "type": "Feature",
            "geometry": {
                "type": "Point",
                "coordinates": [cur_lon, cur_lat, cur_alt],
            },
            "properties": {
                "seedling_id": obj_id,
                "status": status,
                "exg_score": exg_score,
                "marker-color": "#00cc44" if status == "Healthy" else "#ff8800",
                "timestamp": ts,
            },
        })

      if not args.headless:
        color = (0, 255, 0) if status == "Healthy" else (0, 140, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.circle(frame, (cx, cy), 4, (255, 255, 255), -1)
        cv2.putText(
            frame,
            f"ID:{obj_id} | {status} ({exg_score})",
            (x1, y1 - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
        )

  # Очистка памяти от старых треков (защита от утечки RAM при долгих полетах на Jetson)
  if len(track_history) > 500:
    stale_ids = [
        tid for tid in track_history if tid not in active_ids_in_frame
    ]
    for tid in stale_ids:
      del track_history[tid]

  # Расчет реальной скорости потока (Effective Stream FPS)
  elapsed_total = time.perf_counter() - start_stream_time
  stream_fps = frame_idx / elapsed_total if elapsed_total > 0 else 0
  infer_ms = (time.perf_counter() - loop_start) * 1000
  ram_mb = psutil.Process().memory_info().rss / (1024 * 1024)

  if not args.headless:
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (width, crop_y1), (0, 0, 0), -1)
    cv2.rectangle(overlay, (0, crop_y2), (width, height), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, frame)

    cv2.rectangle(frame, (0, crop_y1), (width, crop_y2), (255, 180, 0), 1)
    cv2.line(frame, (0, LINE_Y_FULL), (width, LINE_Y_FULL), (0, 255, 255), 2)

    cv2.putText(
        frame,
        f"Stream FPS: {stream_fps:.1f} (Stride {VID_STRIDE}) | Infer:"
        f" {infer_ms:.0f}ms | RAM: {ram_mb:.0f}MB",
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 0),
        2,
    )
    cv2.putText(
        frame,
        f"Total: {len(counted_ids)} (Healthy: {healthy_count} | Stressed:"
        f" {stressed_count})",
        (15, 62),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 0),
        2,
    )
    cv2.putText(
        frame,
        f"GPS [{gps_mode}]: {cur_lat:.6f}, {cur_lon:.6f}",
        (15, 92),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (200, 220, 255),
        2,
    )

    cv2.imshow("Autonomous Drone Seedling Counter v3", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
      break

cap.release()
if not args.headless:
  cv2.destroyAllWindows()

geojson_data = {"type": "FeatureCollection", "features": geojson_features}
with open("seedlings_map.geojson", "w", encoding="utf-8") as gf:
  json.dump(geojson_data, gf, indent=2)

print(
    f"Done! Processed {frame_idx} frames ({stream_fps:.1f} Stream FPS). Saved"
    f" {len(geojson_features)} seedlings to seedlings_map.geojson"
)

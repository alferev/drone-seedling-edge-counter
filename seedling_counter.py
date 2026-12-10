import csv
from datetime import datetime
import os
import time
import cv2
import numpy as np
import psutil
from ultralytics import YOLO

# 1. Загружаем вашу обученную модель (или базовую yolov8n.onnx для проверки кода)
MODEL_PATH = (
    "seedling_best.onnx"
    if os.path.exists("seedling_best.onnx")
    else "yolov8n.onnx"
)
model = YOLO(MODEL_PATH, task="detect")

# 2. Источник: видео с дрона ('seedlings_test.mp4') или камера (0)
VIDEO_SOURCE = (
    "seedlings_test.mp4" if os.path.exists("seedlings_test.mp4") else 0
)
cap = cv2.VideoCapture(VIDEO_SOURCE)

# Получаем размеры кадра для установки виртуальной линии подсчета по центру
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
LINE_Y = height // 2  # Линия подсчета поперек движения дрона

counted_ids = set()
healthy_count = 0
stressed_count = 0
track_history = {}

# Лог-файл для отчета (имитация бортового журнала)
log_file = "seedling_survey_log.csv"
with open(log_file, mode="w", newline="") as f:
  writer = csv.writer(f)
  writer.writerow(["Timestamp", "Seedling_ID", "ExG_Health_Score", "Status"])


def calculate_exg_status(crop_bgr):
  """Оценка состояния саженца по RGB-индексу Excess Green (2G - R - B)."""
  if crop_bgr.size == 0:
    return 0.0, "Unknown"
  b, g, r = cv2.split(crop_bgr.astype(np.float32))
  exg = np.mean(2 * g - r - b)
  # Порог подбирается под освещение (обычно > 15-20 для здоровой зелени)
  status = "Healthy" if exg > 18.0 else "Stressed"
  return round(float(exg), 1), status


while cap.isOpened():
  start_time = time.perf_counter()
  ret, frame = cap.read()
  if not ret:
    break

  # Инференс + трекинг (imgsz=1280 критичен для мелких 1-3 летних саженцев)
  results = model.track(frame, persist=True, imgsz=1280, verbose=False)

  # Рисуем виртуальную линию подсчета
  cv2.line(frame, (0, LINE_Y), (width, LINE_Y), (0, 255, 255), 2)

  if results[0].boxes.id is not None:
    boxes = results[0].boxes.xyxy.cpu().numpy()
    ids = results[0].boxes.id.int().cpu().tolist()

    for box, obj_id in zip(boxes, ids):
      x1, y1, x2, y2 = map(int, box)
      cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

      # Оценка зелени (ExG) внутри рамки саженца
      crop = frame[max(0, y1) : min(height, y2), max(0, x1) : min(width, x2)]
      exg_score, status = calculate_exg_status(crop)

      # Проверка пересечения виртуальной линии (сверху вниз или снизу вверх)
      prev_y = track_history.get(obj_id, cy)
      track_history[obj_id] = cy

      crossed = (prev_y < LINE_Y <= cy) or (prev_y > LINE_Y >= cy)
      if crossed and obj_id not in counted_ids:
        counted_ids.add(obj_id)
        if status == "Healthy":
          healthy_count += 1
        else:
          stressed_count += 1

        with open(log_file, mode="a", newline="") as f:
          writer = csv.writer(f)
          writer.writerow([
              datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
              obj_id,
              exg_score,
              status,
          ])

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

  # Телеметрия Edge-производительности
  latency_ms = (time.perf_counter() - start_time) * 1000
  fps = 1000 / latency_ms if latency_ms > 0 else 0
  ram_mb = psutil.Process().memory_info().rss / (1024 * 1024)

  cv2.putText(
      frame,
      f"FPS: {fps:.1f} | Latency: {latency_ms:.1f}ms | RAM: {ram_mb:.0f}MB",
      (15, 30),
      cv2.FONT_HERSHEY_SIMPLEX,
      0.7,
      (255, 255, 0),
      2,
  )
  cv2.putText(
      frame,
      f"Total Seedlings: {len(counted_ids)} (Healthy: {healthy_count} |"
      f" Stressed: {stressed_count})",
      (15, 65),
      cv2.FONT_HERSHEY_SIMPLEX,
      0.7,
      (0, 255, 0),
      2,
  )

  cv2.imshow("Autonomous Drone Seedling Counter", frame)
  if cv2.waitKey(1) & 0xFF == ord("q"):
    break

cap.release()
cv2.destroyAllWindows()

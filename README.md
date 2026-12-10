# Autonomous Drone Seedling Counter & Vigor Estimator (Edge AI)

Real-time computer vision pipeline for automated reforestation and forestry inventory from drone nadir footage. Detects young conifer seedlings, tracks them across frames to prevent double-counting, estimates foliage vigor (`Healthy` vs. `Stressed`) via Excess Green Index (ExG), and logs survey telemetry to CSV.

![Demo Inference](demo_screenshot.png)

## Key Features
- **Custom Small-Object Detection:** Trained a custom YOLOv8n model at **1280px** input resolution specifically tuned for small 1–3 year old conifer seedlings against complex post-fire and forestry terrain.
- **Edge-Ready ONNX Inference:** Exported to simplified ONNX (`seedling_best.onnx`) for deployment on embedded edge compute (NVIDIA Jetson / onboard companion computers) without heavy PyTorch dependencies.
- **Multi-Object Tracking & Line-Crossing Logic:** Uses ByteTrack ID persistence with a nadir virtual tripwire to eliminate duplicate counts caused by drone pitch/roll or hover.
- **Automated Vigor Assessment:** Computes the **Excess Green Index (`ExG = 2G - R - B`)** inside each bounding box at the moment of line crossing (minimizing atmospheric haze and perspective distortion).
- **Telemetry & Audit Logging:** Exports timestamped seedling counts, health ratios, and ExG scores to `seedling_survey_log.csv` along with live FPS, latency, and RAM overlays.

## Model & Benchmark Metrics
- **Validation Performance (1280px):** `mAP@0.5: 83.9%` | `Recall: 82.2%` | `Precision: 79.6%`
- **GPU Inference Speed (Tesla T4):** `4.4 ms` per frame (~227 FPS)
- **CPU Edge Benchmark (Laptop CPU, 1280px ONNX):** `~6.3 FPS` (`158 ms` latency, `624 MB` RAM)

## Quick Start

1. **Clone the repository:**
   ```bash
   git clone https://github.com
   cd drone-seedling-edge-counter
   ```

2. **Install dependencies:**
   ```bash
   python -m venv venv
   venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. **Run the seedling counter:**
   Place your drone test footage as `seedlings_test.mp4` in the root folder and run:
   ```bash
   python seedling_counter.py
   ```

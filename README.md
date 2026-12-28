# RipGuard AI — Hybrid Intelligent Rip Current Detection System

> **IIT Guwahati — Project 2**  
> A full-stack multimodal coastal safety system combining **Computer Vision instance segmentation + optical flow**, **live Oceanographic Risk Forecasting (Open-Meteo Marine API)**, **Swimmer-in-Rip hazard tracking**, and a **mobile-friendly real-time alert & SOS dashboard**.

---

## Architecture

```text
Beach Camera / Drone / Upload                     Live Open-Meteo Marine & Weather API
            │                                                  │
            ▼                                                  ▼
   [CV Engine: backend/cv_engine.py]            [Ocean Engine: backend/ocean_engine.py]
   • Primary: YOLO Instance Seg (rip_seg.pt)    • Wave height, period, direction, swell
   • Fallback: Physics-Informed CV Analyzer     • Wave energy flux & steepness
     (foam-gap, dark trough, plume, flow)       • Trained ML Ensemble (Gradient Boosting)
   • Swimmer-in-Rip IoU / proximity check       • Explainable risk factor breakdown
            │                                                  │
            └──────────────────────┬───────────────────────────┘
                                   ▼
                   [Hybrid Fusion: backend/fusion.py]
                   • Dynamic weights (CV + Ocean)
                   • Swimmer-in-Rip safety escalation gate
                                   │
                                   ▼
      [Starlette + WebSocket API] ──► [Mobile-Friendly Dashboard & SOS Alert Center]
      • Live webcam (/ws/live)        • Mask / Heatmap / Flow layer toggles
      • Image & video analysis        • Web Audio siren + SQLite log + CSV export
      • Webhook & Telegram hooks      • One-click manual SOS button
```

---

## Quick Start (Runs Immediately on Local CPU)

```powershell
cd E:\RipGuardAI
python run_server.py
```

Open **`http://127.0.0.1:8000`** in your browser!  
No Node.js build step required, and **zero extra installs** needed if you already have PyTorch/OpenCV/Starlette/scikit-learn/Uvicorn installed (otherwise `pip install -r requirements.txt`).

---

## Train & Upgrade to Deep YOLO Instance Segmentation (Colab / Kaggle GPU)

1. Open [`training/RipGuard_Colab_Training.ipynb`](training/RipGuard_Colab_Training.ipynb) in Google Colab (with T4 GPU) or Kaggle.
2. Connect the **RipVIS** benchmark (`Irikos/RipVIS` on Hugging Face) or a **Roboflow Universe** rip-current segmentation dataset.
3. Run all cells to train and compare:
   - **Baseline**: `yolov8n-seg`
   - **Enhanced**: `yolo11s-seg` with coastal-specific augmentations (glare/HSV shifts, rotation, mosaic, cosine LR)
4. Download `rip_seg.pt` and place it in:
   ```text
   E:\RipGuardAI\models\rip_seg.pt
   ```
5. Install Ultralytics locally:
   ```powershell
   pip install ultralytics
   ```
6. Click **Reload Weights** in the **Alerts & Config** tab (or restart `run_server.py`). RipGuard AI will **automatically switch** from Physics-CV Mode to **YOLO-Seg + Swimmer Detection Mode**.

---

## Training the Oceanographic Risk Model Locally

```powershell
python training/train_ocean_model.py
```

This compares **Ridge Regression**, **Random Forest**, and **Gradient Boosting**, saves the best model to `models/ocean_risk_model.joblib`, and generates report-ready charts in `reports/`:
- `ocean_model_comparison.png`
- `ocean_feature_importance.png`
- `ocean_metrics.json`

> **Academic Transparency Note**: The default training script uses a **physics-guided synthetic coastal dataset** modeled after NOAA/Lushine Rip Current Scale predictors (wave height, period, energy flux, shore-normal angle, tide stage, wind setup). You can plug in real buoy/lifeguard rescue logs anytime via:
> ```powershell
> python training/train_ocean_model.py --csv data/your_real_logs.csv --target risk_score
> ```

---

## Running the CV Benchmark / Ablation Script

```powershell
python training/evaluate_ablation.py
# Or with your labeled dataset:
python training/evaluate_ablation.py --images path/to/images --masks path/to/gt_masks
```

---

## Project Structure

```text
E:\RipGuardAI\
├── run_server.py                     # Single-command launcher
├── requirements.txt                  # Runtime dependencies
├── requirements-train.txt            # Colab/Kaggle GPU training deps
├── backend/
│   ├── config.py                     # Settings, paths & Indian/global beach presets
│   ├── cv_engine.py                  # YOLO-Seg + Physics-CV + Optical Flow + Swimmer check
│   ├── ocean_engine.py               # Live Open-Meteo Marine API + physics + ML ensemble
│   ├── fusion.py                     # Multimodal risk fusion & swimmer escalation gate
│   ├── alerts.py                     # SQLite alert log, CSV export, Webhook/Telegram hooks
│   ├── demo_assets.py                # Synthetic beach rip-channel generator for quick demos
│   └── app.py                        # Starlette REST API & /ws/live WebSocket server
├── static/
│   ├── index.html                    # Mobile-friendly SPA dashboard (zero CDN deps)
│   ├── styles.css                    # Ocean command-center dark responsive theme
│   └── app.js                        # Webcam stream, SVG charts, overlays & SOS logic
├── training/
│   ├── RipGuard_Colab_Training.ipynb # Full GPU training & ablation notebook
│   ├── train_ocean_model.py          # Ocean risk ensemble training & plots
│   └── evaluate_ablation.py          # Latency / Dice / IoU benchmark script
├── models/                           # Trained weights (ocean_risk_model.joblib, rip_seg.pt)
├── reports/                          # Evaluation metrics & report-ready figures
└── data/                             # Persistent settings.json & alerts.db
```

---

## Suggested Enhancements for Extra Credit / Paper Submission

1. **Temporal Video Instance Tracking (ByteTrack / BoT-SORT)**: Assign persistent IDs to rip channels and swimmers across frames to measure dwell time inside a rip zone.
2. **Real Tide Gauge Integration**: Pair Open-Meteo wave forecasts with real coastal tide harmonics / INCOIS (India) or NOAA CO-OPS stations.
3. **Edge Deployment (ONNX / TensorRT / TFLite)**: Deploy the exported `rip_seg.onnx` on a Raspberry Pi 5 / Jetson Nano overlooking a beach watchtower.
4. **Ablation Study for Report**: Compare *(a)* Physics-CV heuristic, *(b)* `yolov8n-seg` baseline, *(c)* `yolo11s-seg` + coastal augmentations, *(d)* + optical flow post-processing, *(e)* + oceanographic hybrid fusion.

# Driver Drowsiness Detection — Starter Project

Real-time drowsiness detection (eye closure, yawning, looking away) using
MediaPipe + OpenCV, plus a CNN comparison model for your paper's results
section.

## 1. Quick Start

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python drowsiness_detector.py
```

Controls while running:
- `q` — quit
- `r` — reset event counters
- `c` — calibrate the eye-closure threshold to your own face (recommended on first run)

No dataset needed for this baseline — it works immediately on any webcam.

## 2. Project Structure

```
drowsiness_detection_project/
├── drowsiness_detector.py   # Baseline 1: real-time EAR/MAR threshold method
├── cnn_train.py             # Baseline 2: trained CNN eye-state classifier
├── requirements.txt
└── README.md
```

## 3. Datasets (for the CNN comparison model & paper)

| Dataset | Contents | Use for | Link |
|---|---|---|---|
| **MRL Eye Dataset** | ~85,000 labeled open/closed eye images | Training `cnn_train.py` | http://mrl.cs.vsb.cz/eyedataset |
| **Yawn-Eye Dataset (Kaggle)** | Open/closed eyes + yawn/no-yawn images | Yawn CNN variant, augment eye classifier | https://www.kaggle.com/datasets/serenaraju/yawn-eye-dataset-new |
| **NTHU-DDD (Driver Drowsiness Detection)** | Real driving videos, labeled drowsy/alert | Full-pipeline evaluation, video-level testing | https://cv.cs.nthu.edu.tw/php/callforpaper/datasets/DDD/ |
| **CEW (Closed Eyes In The Wild)** | ~2,400 subjects, closed/open eyes in the wild | Cross-dataset generalization test | http://parnec.nuaa.edu.cn/_upload/tab/77/ce/2fda19b0d97c1f30e64de8b9a410/9baabf2a-89c0-4c40-be07-96d7d13d97d5.zip (hosted via NUAA CV group site) |
| **DROZY** | Multimodal (video + physiological signals) drowsiness dataset | Stretch goal: multimodal fusion discussion | https://www.drozy.ulg.ac.be/ |

> Note: dataset hosting links occasionally move. If a link is dead, search
> the dataset name directly — all five are widely cited and mirrored.

### Preparing data for `cnn_train.py`
Reorganize any of the above into:
```
dataset/
  train/open/*.jpg   train/closed/*.jpg
  val/open/*.jpg     val/closed/*.jpg
  test/open/*.jpg    test/closed/*.jpg
```
Then:
```bash
pip install tensorflow
python cnn_train.py --data_dir ./dataset --epochs 15
```

## 4. Suggested Team Roles (for a 4–5 person team)

| Role | Responsibility |
|---|---|
| **CV Lead** | Owns `drowsiness_detector.py`, tunes EAR/MAR/yaw thresholds, adds new signals (e.g., PERCLOS) |
| **ML Lead** | Owns `cnn_train.py`, dataset prep, model architecture experiments |
| **Data Engineer** | Downloads/cleans datasets, builds train/val/test splits, handles class imbalance |
| **Evaluation Lead** | Builds the benchmark harness comparing EAR-method vs CNN (accuracy, F1, latency, FPS) |
| **Writer/PM** | Owns the paper draft, related-work survey, coordinates timeline & meetings |

(Roles can double up in a 2–3 person team — CV Lead + ML Lead is the natural split if only two people.)

## 5. 8-Week Timeline

| Week | Milestone |
|---|---|
| 1 | Set up repo, run baseline detector, literature review (5–10 related papers) |
| 2 | Download & clean datasets, build train/val/test splits |
| 3 | Train first CNN eye-state model, get baseline accuracy |
| 4 | Add yawn CNN + head-pose CNN (optional), start building evaluation harness |
| 5 | Run EAR-method vs CNN on same test set, collect metrics |
| 6 | Error analysis (false positives/negatives), tune thresholds & model |
| 7 | Draft paper (methods, results, comparison table, figures) |
| 8 | Polish, internal review, finalize submission |

## 6. Paper Outline

1. **Introduction** — motivation (road safety stats), problem statement, contributions
2. **Related Work** — classical (EAR/MAR, PERCLOS) vs deep-learning drowsiness detection papers
3. **Methodology**
   - 3.1 Baseline 1: EAR/MAR + head-pose threshold pipeline (real-time, no training)
   - 3.2 Baseline 2: CNN eye-state classifier (trained on MRL/Yawn-Eye)
   - 3.3 Evaluation protocol (datasets used, train/test split, metrics)
4. **Experiments & Results**
   - Accuracy, Precision, Recall, F1 for both methods
   - Inference speed (FPS) — real-time method vs CNN
   - Cross-dataset generalization (train on MRL, test on CEW)
   - **Comparison table** (this is your core contribution/novelty)
5. **Discussion** — when threshold methods fail (glasses, lighting, ethnicity bias in datasets), when CNN helps
6. **Limitations & Future Work** — multimodal (DROZY), on-device deployment, real driving conditions
7. **Conclusion**

### Target metrics to report
- Accuracy, Precision, Recall, F1 (both methods, same test set)
- Frames-per-second / inference latency (real-time feasibility)
- False-alarm rate specifically (critical for driver-safety applications)

## 7. Next Steps
- Run `drowsiness_detector.py` and calibrate (`c` key) for your own face/lighting.
- Download the MRL Eye Dataset and organize it into train/val/test.
- Run `cnn_train.py` and record its metrics.
- Build a small script that runs both methods on the same test video and logs metrics side-by-side — that comparison table is your paper's centerpiece.

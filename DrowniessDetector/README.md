# AI-Powered Driver Drowsiness & Distraction Detection

Real-time detection system that monitors a driver's eyes, mouth, and head pose
via webcam, and raises an alert when it detects drowsiness (eye closure,
yawning) or distraction (looking away from the road).

---

## 1. How it works

| Signal | Method | Library |
|---|---|---|
| Eye closure | Eye Aspect Ratio (EAR) on 6 eye landmarks | MediaPipe Face Mesh |
| Yawning | Mouth Aspect Ratio (MAR) on mouth landmarks | MediaPipe Face Mesh |
| Distraction | Head pose (yaw angle) via solvePnP | OpenCV |
| Alert | Visual overlay + audio beep | OpenCV + simpleaudio |

This threshold-based (EAR/MAR) approach is your **baseline**. For the paper's
comparative contribution, also train a **CNN classifier** (open/closed eye,
yawn/no-yawn) on the datasets below and compare accuracy, latency, and
false-alarm rate against the threshold method. That comparison is your novelty.

---

## 2. Setup

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
python drowsiness_detector.py
```

Press `q` to quit. Tune `EAR_THRESHOLD`, `MAR_THRESHOLD`, and
`HEAD_YAW_THRESHOLD` in the script based on your team's own webcam tests —
these vary by camera and lighting.

---

## 3. Public datasets (for training the CNN comparison model)

- **NTHU Drowsy Driver Detection (NTHU-DDD)** — 36 subjects, 5 lighting/glasses
  scenarios, drowsy vs normal labels. Search "NTHU-DDD dataset" (CVLab, National
  Tsing Hua University) — commonly available via the official CVLab request form
  or mirrored on Kaggle/GitHub.
- **MRL Eye Dataset** — ~85,000 open/closed eye images, varied lighting.
  Available on Kaggle ("MRL Eye Dataset").
- **Yawn-Eye-Dataset** — 4 classes: Open, Closed, Yawn, No Yawn. Available on
  Kaggle ("Drowsiness Detection Dataset" / "Yawn Eye Dataset").
- **CEW (Closed Eyes in the Wild)** — ~2,400 face images, closed/open eyes,
  varied ethnicities. Good for testing generalization.
- **DROZY** — 14 subjects with KSS (Karolinska Sleepiness Scale) scores, useful
  if you want to correlate model output with a clinical drowsiness scale.

Start with **MRL Eye Dataset + Yawn-Eye-Dataset** — smallest setup effort,
already split by class, good for a quick CNN baseline.

---

## 4. Suggested team split (4 people)

1. **Signal pipeline** — build/tune the EAR, MAR, head-pose logic (this script).
2. **CNN model** — train eye-state + yawn classifiers on MRL/Yawn datasets,
   report accuracy/precision/recall/F1.
3. **Integration + alert system** — merge CNN inference into the live pipeline,
   build the event logging (for the "results" section of your paper), optionally
   add a simple Streamlit dashboard showing live EAR/MAR graphs.
4. **Evaluation + paper writing** — design the test protocol (e.g., record team
   members pretending to be drowsy), collect metrics, write related work,
   methodology, results, discussion.

---

## 5. Timeline (6–8 weeks)

| Week | Task |
|---|---|
| 1 | Literature review, dataset download, environment setup |
| 2 | Get baseline (this script) working reliably on webcam |
| 3–4 | Train CNN classifiers, compare vs threshold baseline |
| 5 | Integrate CNN into live pipeline, build dashboard/logging |
| 6 | Test with real users (simulated drowsy/distracted behavior), collect metrics |
| 7 | Write paper draft |
| 8 | Polish demo for viva, finalize paper, submit |

---

## 6. Paper outline

**Title:** *Real-Time Multi-Cue Driver Drowsiness and Distraction Detection:
A Comparative Study of Threshold-Based and Deep Learning Approaches*

1. Abstract
2. Introduction (road safety statistics, motivation)
3. Related Work (EAR/MAR papers, CNN-based drowsiness papers — cite NTHU-DDD,
   MRL-based studies)
4. Methodology
   - 4.1 Threshold-based pipeline (EAR/MAR/head pose)
   - 4.2 CNN-based classifier (architecture, training details)
   - 4.3 Fusion / decision logic
5. Experimental Setup (datasets, hardware, evaluation protocol)
6. Results (accuracy, precision/recall/F1, latency, false alarm rate — table
   comparing both approaches)
7. Discussion (trade-offs: speed vs accuracy, real-world limitations —
   glasses, lighting, night driving)
8. Conclusion & Future Work (edge deployment, in-vehicle integration)

**Target venues:** IEEE conferences on intelligent transportation/computer
vision, or Scopus-indexed journals in applied AI/road safety.

---

## 7. Evaluation metrics to report

- Accuracy, Precision, Recall, F1-score (for CNN classifier)
- False alarm rate (how often it alerts when driver is actually fine — reviewers
  care a lot about this for safety systems)
- Detection latency (time from eye closure to alert triggering)
- Frames per second (real-time feasibility claim)

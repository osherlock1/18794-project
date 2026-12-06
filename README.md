# ASL Sign Recognition (18-794 project)

Isolated American Sign Language (ASL) sign recognition from body landmarks. Given a short video of someone signing a single word, the model predicts which of **250 signs** it is (the PopSign / Kaggle *Isolated Sign Language Recognition* vocabulary).

Instead of raw video, the model works on **MediaPipe Holistic landmarks**: 144 selected points from the hands, lips, eyes, eyebrows and upper body. The final model is a **part-attention transformer**:

- the dominant hand, non-dominant hand and face are each embedded with their own causal 1D-conv stack;
- factorized transformer blocks alternate **temporal attention** (causal, with rotary position embeddings) and **cross-part attention** between the three parts at each time step;
- a cumulative-mean readout gives a prediction at every time step, so the model can also run live on a webcam.

The repo contains the data pipeline, training scripts, experiment notebooks (including embedding ablations) and a live webcam demo.

## Setup

Use **Python 3.9–3.12**. `mediapipe==0.10.21` (needed by the demo) has no wheels for Python 3.13.

```
python3.12 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

You might need to run
```
pip install -e .
```

## Live demo

The demo lives in `demo_code/` and needs only the files in that folder (trained weights `best_model_ema.pt`, normalization stats `norm.pt`, `labels.json`, `selected_landmarks.json`). It runs on CPU.

Pipeline: webcam → MediaPipe Holistic → 144 landmarks → resampled to 30 fps → sign segmentation (a sign starts when a hand appears and ends when the hands leave the frame) → model → prediction.

### Web app (Streamlit)

```
source venv/bin/activate
streamlit run demo_code/app.py
```

Open the link it prints (usually http://localhost:8501), press **START** and allow camera access. Use **SELECT DEVICE** to choose a different camera (e.g. your laptop instead of an iPhone).

- Sign inside the bright box: that 3:4 area is what the model sees.
- Raise your hand(s) to start a sign and lower them out of frame to finish it; the prediction and a history of signs appear on the right.
- If **Dominant hand seen** stays ❌ while your signing hand is up, turn on **Mirror camera** in the sidebar.

### Desktop version (OpenCV window)

```
cd demo_code
python demo.py
```

Keys: `m` mirror, `r` reset, `q` quit. If it opens the wrong camera (e.g. an iPhone via Continuity Camera), change `CAM_INDEX` at the top of `demo.py`.

### Troubleshooting

- **`module 'mediapipe' has no attribute 'solutions'`**: your environment is on Python 3.13 or a newer mediapipe. Recreate the venv with Python 3.12.
- **Window/stream closes right away or stays black (macOS)**: give your terminal app (Terminal, iTerm or VS Code) camera access in System Settings → Privacy & Security → Camera, then fully quit and reopen it.
- **`python app.py` prints `missing ScriptRunContext` and exits**: Streamlit apps must be started with `streamlit run`.

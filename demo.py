"""
Live webcam demo for the causal part-attention ASL model.

Pipeline per camera frame:
  webcam -> center-crop to 3:4 portrait -> MediaPipe Holistic (0.10.21)
  -> 144 selected landmarks (x, y; NaN = undetected)
  -> resample to a fixed 30 Hz grid by timestamp (velocity features assume ~30 fps)
  -> start/end detection with hysteresis
  -> every RUN_EVERY frames: prep_clip -> features -> model -> last-step logits
  -> at hands-down: final answer on the full buffer, locked in on screen

Setup (one-time):
  1. In the Kaggle notebook, save what the demo needs:
        torch.save(raw_model.state_dict(), "best_model.pt")        # already done by the loop
        torch.save(norm, "norm.pt")                                  # norm dict from prepare()
        labels = meta.drop_duplicates("label").sort_values("label")["sign"].tolist()
        json.dump(labels, open("labels.json", "w"))                  # index -> sign name
  2. Copy these notebook cells, in order, into asl_core.py next to this file:
        constants cell (S, MCPS, TIPS, ASPECT, T_MAX, PARTS, IDX_SLICES ...),
        pipeline.py, embedders / attention / blocks / PartAttentionModel cells.
     Remove the debug prints and any Kaggle-only code (paths, wandb, loaders).
     Keep ASPECT = 0.75: the demo crops the webcam to 3:4, the same as the training videos.
  3. Same venv as the PopSign extractor: mediapipe==0.10.21, numpy<2, plus torch and opencv-python.

Keys:  q = quit   m = toggle mirroring the camera feed   r = reset
"""
import json
import time
from collections import deque

import cv2
import numpy as np
import torch
import mediapipe as mp

import asl_core  # your exported notebook code
from asl_core import prep_clip, features, PartAttentionModel

# ---------------------------------------------------------------- config
CKPT = "best_model_ema.pt"
NORM = "norm.pt"
LABELS = "labels.json"
SELECTED = "selected_landmarks.json"
MODEL_KW = dict(n_cls=250)  # same constructor args as in the notebook

CAM_INDEX = 0
TARGET_FPS = 30.0          # training data is 29.9 fps
MAX_GAP_S = 0.25           # longer stall than this -> don't interpolate across it
START_FRAMES = 3           # consecutive hand frames to start a sign
END_FRAMES = 6             # consecutive no-hand frames to end it
RUN_EVERY = 2              # running guess every N grid frames
MIN_FRAMES = 5             # show nothing before this many frames
MAX_RUNNING = 128          # running display uses the last 128 frames only
CONF_SHOW = 0.5
EMA = 0.5                  # smoothing of the running probabilities
MODEL_COMPLEXITY = 1       # 0 is faster but detects hands less reliably

torch.set_grad_enabled(False)

# ---------------------------------------------------------------- landmark selection
# Kaggle 543 order: face 0-467, left_hand 468-488, pose 489-521, right_hand 522-542.
FACE0, LH0, POSE0, RH0 = 0, 468, 489, 522


def load_selected():
    """Indices (into the 543 Kaggle order) of the 144 selected landmarks, in your order.

    Adapt the key below to how selected_landmarks.json stores the landmark order
    (or import the equivalent helper from popsign_extract.py).
    """
    sel = json.load(open(SELECTED))

    def candidates(obj, path=""):
        """Every list in the JSON that looks like 144 indices into the 543 order."""
        if isinstance(obj, dict):
            for k, v in obj.items():
                yield from candidates(v, f"{path}/{k}")
        elif isinstance(obj, list):
            flat = obj
            if obj and all(isinstance(x, list) for x in obj):       # e.g. [[part, index], ...]
                flat = [x[-1] for x in obj]
            if (len(flat) == 144 and all(isinstance(x, int) for x in flat)
                    and 0 <= min(flat) and max(flat) < 543 and len(set(flat)) == 144):
                yield path, flat

    found = list(candidates(sel))
    if not found:
        def shape(o, d=0):
            if isinstance(o, dict):
                return {k: shape(v, d + 1) for k, v in o.items()} if d < 2 else "{...}"
            if isinstance(o, list):
                return f"list[{len(o)}] e.g. {o[:3]}"
            return repr(o)
        raise SystemExit("No 144-index landmark list in selected_landmarks.json. Structure:\n"
                         + json.dumps(shape(sel), indent=2, default=str))
    path, idx = found[0]
    print(f"landmark order from {SELECTED}:{path}")
    return np.asarray(idx, dtype=np.int64)


SEL = load_selected()
# positions of the two wrists inside the 144-array (for hand-present detection)
WRISTS = [int(np.where(SEL == LH0)[0][0]), int(np.where(SEL == RH0)[0][0])]
DOM_WRIST = int(np.where(SEL == RH0)[0][0])   # dominant hand lives in the right_hand slot


def holistic_to_144(res):
    """MediaPipe Holistic result -> (144, 2) float32, NaN where undetected."""
    full = np.full((543, 2), np.nan, dtype=np.float32)

    def fill(lms, start, n):
        if lms is not None:
            pts = np.array([[p.x, p.y] for p in lms.landmark[:n]], dtype=np.float32)
            full[start:start + len(pts)] = pts

    fill(res.face_landmarks, FACE0, 468)
    fill(res.left_hand_landmarks, LH0, 21)
    fill(res.pose_landmarks, POSE0, 33)
    fill(res.right_hand_landmarks, RH0, 21)
    return full[SEL]


# ---------------------------------------------------------------- 30 Hz resampler
class Resampler:
    """Turns irregular (timestamp, frame) pairs into frames on a fixed 30 Hz grid.

    Linear interpolation; a frame is NaN wherever either neighbour is NaN,
    the same rule as the training speed resampling.
    """

    def __init__(self, fps):
        self.dt = 1.0 / fps
        self.reset()

    def reset(self):
        self.prev = None
        self.next_t = None

    def push(self, t, x):
        if self.prev is None or t - self.prev[0] > MAX_GAP_S:
            self.prev, self.next_t = (t, x), t + self.dt
            return [x]
        t0, x0 = self.prev
        out = []
        while self.next_t <= t:
            a = (self.next_t - t0) / (t - t0)
            out.append(x0 * (1 - a) + x * a)      # NaN propagates from either side
            self.next_t += self.dt
        self.prev = (t, x)
        return out


# ---------------------------------------------------------------- model
labels = json.load(open(LABELS))
norm = torch.load(NORM, map_location="cpu")
model = PartAttentionModel(**MODEL_KW)
model.load_state_dict(torch.load(CKPT, map_location="cpu"))
model.eval()


def predict(frames):
    """frames: list of (144, 2) arrays -> probabilities (250,) or None."""
    clip = np.stack(frames).astype(np.float32)
    out = prep_clip(clip)                    # <- adapt if prep_clip returns more/other items
    raw, stride = out[0], out[1]
    if raw.shape[0] < 2:
        return None
    raw_t = torch.from_numpy(np.ascontiguousarray(raw))[None]          # (1, L', 144, 2)
    strides = torch.tensor([stride], dtype=torch.float32)
    dom, nondom, face, mask = features(raw_t, strides, norm)
    logits = model(dom, nondom, face, mask)                            # (1, T, 250)
    step = raw.shape[0] // 2 - 1                                       # last valid pooled step
    return torch.softmax(logits[0, step].float(), -1).numpy()


# ---------------------------------------------------------------- segmenter
def hand_present(x):
    return bool(np.isfinite(x[WRISTS, 0]).any())


class Segmenter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.state = "idle"
        self.pre = deque(maxlen=START_FRAMES)
        self.buf = []
        self.no_hand = 0
        self.since_run = 0
        self.probs = None

    def push(self, x):
        """Returns ('running', probs) / ('final', probs) / None."""
        has = hand_present(x)
        if self.state == "idle":
            self.pre.append(x if has else None)
            if len(self.pre) == START_FRAMES and all(f is not None for f in self.pre):
                self.state, self.buf, self.no_hand, self.since_run, self.probs = (
                    "signing", list(self.pre), 0, 0, None)
            return None

        self.buf.append(x)
        self.no_hand = 0 if has else self.no_hand + 1
        if self.no_hand >= END_FRAMES:
            frames = self.buf[:-self.no_hand]
            self.state, self.pre = "idle", deque(maxlen=START_FRAMES)
            p = predict(frames) if len(frames) >= MIN_FRAMES else None
            return ("final", p) if p is not None else None

        self.since_run += 1
        if len(self.buf) >= MIN_FRAMES and self.since_run >= RUN_EVERY:
            self.since_run = 0
            p = predict(self.buf[-MAX_RUNNING:])
            if p is not None:
                self.probs = p if self.probs is None else EMA * p + (1 - EMA) * self.probs
                return ("running", self.probs)
        return None


# ---------------------------------------------------------------- display helpers
def top_k(p, k=3):
    i = np.argsort(p)[::-1][:k]
    return [(labels[j], float(p[j])) for j in i]


def crop_3x4(frame):
    h, w = frame.shape[:2]
    tw = int(round(h * 3 / 4))
    if tw <= w:
        x0 = (w - tw) // 2
        return frame[:, x0:x0 + tw]
    th = int(round(w * 4 / 3))
    y0 = (h - th) // 2
    return frame[y0:y0 + th]


def put(img, text, y, color=(255, 255, 255), scale=0.6):
    cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


# ---------------------------------------------------------------- main loop
def main():
    cap = cv2.VideoCapture(CAM_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)

    holistic = mp.solutions.holistic.Holistic(
        static_image_mode=False, model_complexity=MODEL_COMPLEXITY,
        refine_face_landmarks=False)

    resampler, seg = Resampler(TARGET_FPS), Segmenter()
    mirror = False
    mp_ms, model_ms = deque(maxlen=30), deque(maxlen=30)
    running, final = None, None

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = time.perf_counter()
        frame = crop_3x4(frame)
        if mirror:
            frame = cv2.flip(frame, 1)

        t0 = time.perf_counter()
        res = holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        mp_ms.append((time.perf_counter() - t0) * 1000)
        x = holistic_to_144(res)

        for g in resampler.push(t, x):
            t1 = time.perf_counter()
            out = seg.push(g)
            if out is not None:
                model_ms.append((time.perf_counter() - t1) * 1000)
                kind, p = out
                if kind == "running":
                    running = p
                else:
                    final, running = p, None

        # ---- overlay
        view = frame.copy()
        for lms in (res.left_hand_landmarks, res.right_hand_landmarks):
            if lms is not None:
                mp.solutions.drawing_utils.draw_landmarks(
                    view, lms, mp.solutions.holistic.HAND_CONNECTIONS)
        dom_ok = np.isfinite(x[DOM_WRIST, 0])
        put(view, f"MediaPipe {np.mean(mp_ms):.0f} ms | model {np.mean(model_ms) if model_ms else 0:.1f} ms",
            20, scale=0.5)
        put(view, f"{seg.state}  mirror={'on' if mirror else 'off'}  "
                  f"dominant slot: {'yes' if dom_ok else 'no'}", 40, scale=0.5)
        y = 75
        if seg.state == "signing" and running is not None:
            tk = top_k(running)
            if tk[0][1] >= CONF_SHOW:
                put(view, f"{tk[0][0]}  {tk[0][1]:.2f}", y, (0, 255, 255), 0.9)
            else:
                for name, pr in tk:
                    put(view, f"{name}  {pr:.2f}", y, (200, 200, 200), 0.6)
                    y += 24
        elif final is not None:
            name, pr = top_k(final, 1)[0]
            put(view, f"FINAL: {name}  {pr:.2f}", y, (0, 255, 0), 1.0)

        cv2.imshow("ASL demo", view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("m"):
            mirror = not mirror
            resampler.reset(); seg.reset()
        if key == ord("r"):
            resampler.reset(); seg.reset(); running = final = None

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
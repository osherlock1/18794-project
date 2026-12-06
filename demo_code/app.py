"""Streamlit web version of the live ASL demo.

Run from anywhere:
    streamlit run demo_code/app.py

The browser opens the webcam and streams it to this Python process over WebRTC
(streamlit-webrtc); each frame goes through the same pipeline as demo.py
(MediaPipe Holistic -> 30 Hz resampler -> segmenter -> model) and comes back annotated.
demo.py is reused unchanged; it is imported, not run.
"""
import os
import threading
import time
from collections import deque
from pathlib import Path

# demo.py / asl_core.py open their files by relative path, so import them from their own folder.
os.chdir(Path(__file__).resolve().parent)

import av
import cv2
import numpy as np
import streamlit as st
import torch
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer

import demo  # loads labels, norm stats and model weights once per server process
from demo import (DOM_WRIST, MODEL_COMPLEXITY, Resampler, Segmenter, TARGET_FPS,
                  crop_3x4, holistic_to_144, mp, put, top_k)

HISTORY_LEN = 12


class ASLProcessor(VideoProcessorBase):
    """One per browser session: its own MediaPipe graph, resampler and segmenter."""

    def __init__(self):
        self.holistic = mp.solutions.holistic.Holistic(
            static_image_mode=False, model_complexity=MODEL_COMPLEXITY,
            refine_face_landmarks=False)
        self.resampler, self.seg = Resampler(TARGET_FPS), Segmenter()
        self.lock = threading.Lock()
        self.mirror = False
        self.conf_show = demo.CONF_SHOW
        self.running = self.final = None
        self.history = deque(maxlen=HISTORY_LEN)       # (label, prob) of finished signs
        self.mp_ms, self.model_ms = deque(maxlen=30), deque(maxlen=30)
        self.dom_ok = False

    # ---- called from the Streamlit script thread
    def reset(self, clear_history=False):
        with self.lock:
            self.resampler.reset(); self.seg.reset()
            self.running = self.final = None
            if clear_history:
                self.history.clear()

    def set_mirror(self, on):
        if on != self.mirror:
            with self.lock:
                self.mirror = on
                self.resampler.reset(); self.seg.reset()   # same as pressing 'm' in demo.py

    def snapshot(self):
        with self.lock:
            return dict(state=self.seg.state, running=self.running, final=self.final,
                        history=list(self.history), dom_ok=self.dom_ok,
                        mp_ms=float(np.mean(self.mp_ms)) if self.mp_ms else 0.0,
                        model_ms=float(np.mean(self.model_ms)) if self.model_ms else 0.0)

    # ---- called from the WebRTC worker thread, once per (latest) frame
    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        t = frame.time if frame.time is not None else time.perf_counter()
        # demo.py's torch.set_grad_enabled(False) only applies to the main thread; this runs on a WebRTC worker.
        with self.lock, torch.inference_mode():
            if self.mirror:
                img = cv2.flip(img, 1)          # centre crop, so flipping before or after cropping is the same
            crop = crop_3x4(img)                # the model was trained on 3:4 portrait video: only this goes to MediaPipe

            t0 = time.perf_counter()
            res = self.holistic.process(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            self.mp_ms.append((time.perf_counter() - t0) * 1000)
            x = holistic_to_144(res)
            self.dom_ok = bool(np.isfinite(x[DOM_WRIST, 0]))

            for g in self.resampler.push(t, x):
                t1 = time.perf_counter()
                out = self.seg.push(g)
                if out is not None:
                    self.model_ms.append((time.perf_counter() - t1) * 1000)
                    kind, p = out
                    if kind == "running":
                        self.running = p
                    else:
                        self.final, self.running = p, None
                        self.history.appendleft(top_k(p, 1)[0])

            view = self._overlay(img, res)
        return av.VideoFrame.from_ndarray(view, format="bgr24")

    def _overlay(self, img, res):
        """Full camera frame, dimmed outside the 3:4 area the model sees, with that area outlined."""
        view = (img * 0.45).astype(np.uint8)
        h, w = img.shape[:2]
        ch, cw = crop_3x4(img).shape[:2]
        y0, x0 = (h - ch) // 2, (w - cw) // 2
        view[y0:y0 + ch, x0:x0 + cw] = img[y0:y0 + ch, x0:x0 + cw]
        cv2.rectangle(view, (x0, y0), (x0 + cw - 1, y0 + ch - 1), (255, 255, 255), 2)
        inner = view[y0:y0 + ch, x0:x0 + cw]   # a view: landmarks (normalised to the crop) are drawn in place
        for lms in (res.left_hand_landmarks, res.right_hand_landmarks):
            if lms is not None:
                mp.solutions.drawing_utils.draw_landmarks(
                    inner, lms, mp.solutions.holistic.HAND_CONNECTIONS)
        y = 30
        if self.seg.state == "signing" and self.running is not None:
            name, pr = top_k(self.running, 1)[0]
            if pr >= self.conf_show:
                put(view, f"{name}  {pr:.2f}", y, (0, 255, 255), 0.9)
        elif self.final is not None:
            name, pr = top_k(self.final, 1)[0]
            put(view, f"FINAL: {name}  {pr:.2f}", y, (0, 255, 0), 1.0)
        return view

    def on_ended(self):
        self.holistic.close()


# ---------------------------------------------------------------- page
st.set_page_config(page_title="ASL sign recognition", layout="wide")
st.title("Live ASL sign recognition")
st.caption("Raise your hand(s) to start a sign; lower them out of frame to finish it. "
           f"{len(demo.labels)}-sign vocabulary.")

with st.sidebar:
    st.header("Settings")
    mirror = st.toggle("Mirror camera", value=False,
                       help="Turn on if 'dominant hand seen' stays off while your signing hand is up.")
    conf_show = st.slider("Confidence to show a running guess", 0.0, 1.0, float(demo.CONF_SHOW), 0.05)
    reset = st.button("Reset", use_container_width=True)
    with st.expander("Vocabulary"):
        st.write(", ".join(demo.labels))

left, right = st.columns([5, 2])
with left:
    ctx = webrtc_streamer(
        key="asl",
        mode=WebRtcMode.SENDRECV,
        video_processor_factory=ASLProcessor,
        media_stream_constraints={"video": {"width": 1280, "height": 720, "frameRate": 30},
                                  "audio": False},
        rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
        video_html_attrs={"style": {"width": "100%"}, "autoPlay": True, "controls": False, "muted": True},
        async_processing=True,
    )
    st.caption("Sign inside the bright box: that 3:4 area is what the model sees.")

with right:
    status_box, pred_box, hist_box = st.empty(), st.empty(), st.empty()

proc = ctx.video_processor
if proc is not None:
    proc.set_mirror(mirror)
    proc.conf_show = conf_show
    if reset:
        proc.reset(clear_history=True)

if not ctx.state.playing:
    with right:
        st.info("Press **START** and allow camera access. "
                "Use **SELECT DEVICE** to pick your laptop camera instead of your phone.")

# Refresh the side panel while the stream runs. Any widget change reruns the script and restarts this loop.
while ctx.state.playing:
    proc = ctx.video_processor
    if proc is None:
        time.sleep(0.1)
        continue
    s = proc.snapshot()

    status_box.markdown(
        f"**State:** `{s['state']}` &nbsp;·&nbsp; "
        f"**Dominant hand seen:** {'✅' if s['dom_ok'] else '❌'}  \n"
        f"MediaPipe {s['mp_ms']:.0f} ms · model {s['model_ms']:.1f} ms")

    with pred_box.container():
        if s["state"] == "signing" and s["running"] is not None:
            st.subheader("Current guess")
            for name, pr in top_k(s["running"], 3):
                st.progress(pr, text=f"{name} — {pr:.2f}")
        elif s["final"] is not None:
            name, pr = top_k(s["final"], 1)[0]
            st.subheader("Last sign")
            st.markdown(f"## {name}")
            st.progress(pr, text=f"confidence {pr:.2f}")
        else:
            st.subheader("Waiting for a sign…")

    with hist_box.container():
        if s["history"]:
            st.subheader("History")
            st.markdown("  \n".join(f"{i + 1}. **{n}** ({p:.2f})" for i, (n, p) in enumerate(s["history"])))

    time.sleep(0.2)

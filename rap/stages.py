"""Local frame tracking and ASR stages."""
import wave


def transcriber(path):
    import numpy as np
    import torch
    from transformers import pipeline

    asr = pipeline("automatic-speech-recognition", model=str(path), device=0,
                   dtype=torch.float16)

    def decode(file):
        with wave.open(str(file), "rb") as f:
            if (f.getframerate(), f.getsampwidth(), f.getnchannels()) != (16000, 2, 1):
                raise ValueError("expected 16 kHz mono PCM16 WAV")
            if not 0 < f.getnframes() <= 480000:
                raise ValueError("audio must be >0 and <=30 seconds")
            samples = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2")
            if len(samples) != f.getnframes():
                raise ValueError("truncated WAV")
        return asr(samples.astype(np.float32)/32768, generate_kwargs={"task": "transcribe"})["text"].strip()
    return decode


def tracker(path):
    from ultralytics import YOLO
    current, model = None, None

    def detect(game, image):
        nonlocal current, model
        if current != game:
            model = YOLO(str(path))
            current = game
        result = model.track(image, tracker="bytetrack.yaml", classes=[0], persist=True,
                             device=0, verbose=False)[0]
        boxes = result.boxes
        if boxes is None or boxes.id is None:
            return []
        return [dict(id=int(idx), box=[x, y, u-x, v-y], confidence=conf)
                for idx, (x,y,u,v), conf in zip(boxes.id.tolist(), boxes.xyxy.tolist(),
                                                 boxes.conf.tolist(), strict=True)]
    return detect

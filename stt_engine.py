# core/stt_engine.py

import whisper
import numpy as np
import torch
from typing import Optional
from .latency_tracker import LatencyTracker

class STTEngine:
    """
    Whisper-based STT enforced on GPU.
    """

    def __init__(self, model_name: str = "small.en"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU NOT AVAILABLE! Install GPU PyTorch & ensure NVIDIA drivers!")

        print(f"[STT] Loading Whisper model '{model_name}' on CUDA...")
        self.model = whisper.load_model(model_name).to("cuda")
        print("[DEBUG] Whisper device:", next(self.model.parameters()).device)

        self.latency_tracker = LatencyTracker()

    def transcribe(self, audio: np.ndarray) -> str:
        if audio is None or len(audio) == 0:
            return ""

        audio = whisper.pad_or_trim(audio)

        with self.latency_tracker.measure("stt_decode"):
            mel = whisper.log_mel_spectrogram(audio).to("cuda")

            result = self.model.decode(
                mel,
                whisper.DecodingOptions(
                    language="en",
                    without_timestamps=True,
                    fp16=True,  # GPU OPTIMIZED
                    beam_size=1,
                    temperature=0.2,
                )
            )

        return (result.text or "").strip()

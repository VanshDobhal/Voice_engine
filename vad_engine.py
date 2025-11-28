# core/vad_engine.py

import numpy as np

class RobustVADEngine:
    """
    Hybrid VAD: Energy + Zero-Crossing Rate
    - Filters background noise + silence
    - Adaptive noise floor
    - Low latency + fully offline
    """

    def __init__(self):
        self.noise_floor = 1e-4
        self.alpha = 0.96  # smoother noise adaptation
        self.speech_energy_factor = 2.5
        self.zcr_threshold = 0.02

    def is_speech(self, audio: np.ndarray) -> bool:
        if audio.ndim > 1:
            audio = audio[:, 0]

        # RMS Energy
        rms = np.sqrt(np.mean(audio ** 2) + 1e-9)

        # Update noise floor when below threshold
        if rms < self.noise_floor * self.speech_energy_factor:
            self.noise_floor = (
                self.alpha * self.noise_floor + (1 - self.alpha) * rms
            )

        is_energy_speech = rms > self.noise_floor * self.speech_energy_factor

        # Zero-Crossing Rate
        zcr = np.sum(np.abs(np.diff(np.sign(audio)))) / len(audio)
        is_zcr_speech = zcr > self.zcr_threshold

        return is_energy_speech and is_zcr_speech

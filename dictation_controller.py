import threading
import time
import queue
import torch
import numpy as np
from .stt_engine import STTEngine
from .pipeline import TextPipeline
from .audio_vad import AudioCaptureVAD

class DictationController:
    def __init__(self):
        self.stt_engine = None
        self.pipeline = None
        self.audio_vad = None
        self.is_running = False
        self.thread = None
        self.result_callback = None
        self.status_callback = None
        self.tone = "neutral"
        
    def initialize(self):
        if self.stt_engine is None:
            self.update_status("Loading STT Engine...")
            self.stt_engine = STTEngine()
            
        if self.pipeline is None:
            self.update_status("Loading Text Pipeline...")
            self.pipeline = TextPipeline()
            self.pipeline.set_tone(self.tone)
            
        if self.audio_vad is None:
            self.update_status("Initializing Audio...")
            self.audio_vad = AudioCaptureVAD()
            
        self.warmup()
        self.update_status("Ready")

    def warmup(self):
        self.update_status("Warming up models (1/2)...")
        # Warmup STT with silence/dummy audio
        dummy_audio = np.zeros(16000*1, dtype=np.float32) # 1 sec silence
        try:
            self.stt_engine.transcribe(dummy_audio)
        except Exception as e:
            print(f"STT Warmup failed: {e}")

        self.update_status("Warming up models (2/2)...")
        # Warmup Pipeline
        try:
            self.pipeline.process_with_stats("This is a warmup sentence.")
        except Exception as e:
            print(f"Pipeline Warmup failed: {e}")
            
    def set_callbacks(self, result_cb, status_cb):
        self.result_callback = result_cb
        self.status_callback = status_cb

    def update_status(self, status):
        if self.status_callback:
            self.status_callback(status)

    def set_tone(self, tone):
        self.tone = tone
        if self.pipeline:
            self.pipeline.set_tone(tone)

    def start_dictation(self):
        if self.is_running:
            return
        
        self.is_running = True
        self.thread = threading.Thread(target=self._run_loop, daemon=True)
        self.thread.start()
        self.update_status("Listening...")

    def stop_dictation(self):
        self.is_running = False
        self.update_status("Stopping...")

    def _run_loop(self):
        while self.is_running:
            try:
                # Capture
                self.update_status("Listening...")
                # We use a short timeout so we can check is_running frequently if needed, 
                # but VAD usually returns when silence is found.
                audio, end_time = self.audio_vad.capture_segment(timeout_seconds=5)
                
                if not self.is_running:
                    break
                    
                if audio is None or len(audio) == 0:
                    continue
                    
                self.update_status("Processing...")
                
                # STT
                stt_start = time.time()
                raw_text = self.stt_engine.transcribe(audio)
                stt_duration = (time.time() - stt_start) * 1000
                
                if not raw_text:
                    continue
                    
                # Pipeline
                final_text, stats = self.pipeline.process_with_stats(raw_text)
                
                # Add STT latency to stats
                stats['stt_ms'] = stt_duration
                stats['total_ms'] = stats.get('total_ms', 0) + stt_duration
                
                if self.result_callback:
                    self.result_callback(final_text, stats)
                    
            except Exception as e:
                print(f"Error in dictation loop: {e}")
                self.update_status("Error")
                time.sleep(1)
                
        self.update_status("Idle")

import pyaudio
import webrtcvad
import collections
import numpy as np
import time

class AudioCaptureVAD:
    def __init__(self, sample_rate=16000, frame_duration_ms=30, vad_mode=3):
        self.sample_rate = sample_rate
        self.frame_duration_ms = frame_duration_ms
        self.frame_size = int(sample_rate * frame_duration_ms / 1000)
        self.vad = webrtcvad.Vad(vad_mode)
        self.pa = pyaudio.PyAudio()
        self.stream = None
        
    def start_stream(self):
        if self.stream is None:
            self.stream = self.pa.open(
                format=pyaudio.paInt16,
                channels=1,
                rate=self.sample_rate,
                input=True,
                frames_per_buffer=self.frame_size
            )
            
    def stop_stream(self):
        if self.stream is not None:
            self.stream.stop_stream()
            self.stream.close()
            self.stream = None
            
    def capture_segment(self, padding_ms=300, silence_threshold_ms=500, timeout_seconds=10):
        """
        Captures audio until speech is detected and then silence is detected.
        Returns a numpy array of float32.
        """
        self.start_stream()
            
        num_padding_frames = int(padding_ms / self.frame_duration_ms)
        ring_buffer = collections.deque(maxlen=num_padding_frames)
        
        triggered = False
        voiced_frames = []
        num_silence_frames = 0
        silence_frames_threshold = int(silence_threshold_ms / self.frame_duration_ms)
        
        start_time = time.time()
        
        # print("[VAD] Listening for speech...")
        
        while True:
            if time.time() - start_time > timeout_seconds and not triggered:
                # print("[VAD] Timeout waiting for speech.")
                return None, 0

            try:
                data = self.stream.read(self.frame_size, exception_on_overflow=False)
            except Exception as e:
                print(f"[VAD] Error reading audio: {e}")
                break
                
            is_speech = self.vad.is_speech(data, self.sample_rate)
            
            if not triggered:
                ring_buffer.append(data)
                if is_speech:
                    # print("[VAD] Speech detected! Recording...")
                    triggered = True
                    voiced_frames.extend(ring_buffer)
                    ring_buffer.clear()
            else:
                voiced_frames.append(data)
                if not is_speech:
                    num_silence_frames += 1
                    if num_silence_frames > silence_frames_threshold:
                        # print("[VAD] Silence detected. Stopping.")
                        break
                else:
                    num_silence_frames = 0
                    
        # Convert to numpy float32
        if not voiced_frames:
            return None, 0
            
        raw_bytes = b''.join(voiced_frames)
        # PyAudio gives Int16, Whisper needs Float32
        audio_int16 = np.frombuffer(raw_bytes, dtype=np.int16)
        audio_float32 = audio_int16.astype(np.float32) / 32768.0
        
        # Return audio and the timestamp when silence was detected (approx end of speech)
        # If we timed out, use current time. If we broke on silence, it was a bit earlier.
        # But for "latency after pause", we can use the time we decided to stop.
        speech_end_time = time.time()
        
        return audio_float32, speech_end_time

    def capture_manual(self, stop_condition_func):
        """
        Captures audio until stop_condition_func() returns True.
        Returns (audio_float32, end_time).
        """
        self.start_stream()
        frames = []
        
        # print("[VAD] Manual recording started...")
        
        while True:
            if stop_condition_func():
                # print("[VAD] Manual stop triggered.")
                break
                
            try:
                data = self.stream.read(self.frame_size, exception_on_overflow=False)
                frames.append(data)
            except Exception as e:
                print(f"[VAD] Error reading audio: {e}")
                break
        
        speech_end_time = time.time()
        
        if not frames:
            return None, speech_end_time
            
        raw_bytes = b''.join(frames)
        audio_int16 = np.frombuffer(raw_bytes, dtype=np.int16)
        audio_float32 = audio_int16.astype(np.float32) / 32768.0
        
        return audio_float32, speech_end_time

    def close(self):
        self.stop_stream()
        self.pa.terminate()

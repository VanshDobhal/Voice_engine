# core/pipeline.py

import re
import time
import torch

from .filler_removal import FillerRemoval
from .repetition_filter import RepetitionFilter
from .formatter import Formatter
from .noise_filter import NoiseFilter
from .grammar_corrector_small import GrammarCorrectorSmall
from .tone_formatter import ToneFormatter
from .semantic_cleaner import SemanticCleaner
from .clause_splitter import ClauseSplitter


class TextPipeline:
    def __init__(self):
        print("[Pipeline] Initializing (Batched GPU Optimized T5-small)...")

        # CPU-side components
        self.noise_filter = NoiseFilter()
        self.filler_remover = FillerRemoval()
        self.repetition_filter = RepetitionFilter()
        self.semantic_cleaner = SemanticCleaner()
        self.clause_splitter = ClauseSplitter()

        # Text polishers
        self.formatter = Formatter()
        self.tone_formatter = ToneFormatter()
        self.tone_formatter.set_mode("neutral")  # can be changed via set_tone()

        # GPU grammar model (small, batched)
        self.grammar_corrector = GrammarCorrectorSmall()

    def set_tone(self, mode: str):
        self.tone_formatter.set_mode(mode)

    def cpu_clean(self, text, metadata=None):
        """
        CPU-only fast cleanup before hitting GPU.
        """
        text = self.noise_filter.filter_noise(text, metadata)
        text = self.filler_remover.remove_fillers(text)
        text = self.repetition_filter.remove_repetition(text)
        text = self.semantic_cleaner.clean(text)
        return text

    def process_with_stats(self, raw_text: str, metadata: dict = None):
        if not raw_text or not raw_text.strip():
            return "", {}

        total_start = time.time()

        # Normalize smart quotes
        raw_text = (
            raw_text.replace("’", "'")
            .replace("‘", "'")
            .replace("“", '"')
            .replace("”", '"')
        )

        # 1) CPU cleaning
        t0 = time.time()
        text = self.cpu_clean(raw_text, metadata)
        cpu_clean_time = (time.time() - t0) * 1000

        # 2) Clause splitting → sentence list
        t1 = time.time()
        split_text = self.clause_splitter.split_long_sentences(text)
        sentences = split_text.split(". ")
        sentences = [s.strip().rstrip(".") for s in sentences if s.strip()]
        split_time = (time.time() - t1) * 1000

        # print(f"📝 Sentence Count: {len(sentences)}")

        if not sentences:
            return "", {}

        # 3) Batched GPU grammar correction
        t2 = time.time()
        corrected_sentences = self.grammar_corrector.correct_batch(sentences)
        gpu_time = (time.time() - t2) * 1000

        # Join back
        corrected_text = ". ".join(corrected_sentences)

        # 4) Final formatting + tone
        t3 = time.time()
        corrected_text = self.formatter.format_text(corrected_text)
        corrected_text = self.tone_formatter.process(corrected_text)
        corrected_text = self.formatter.format_text(corrected_text)
        format_time = (time.time() - t3) * 1000

        total_time = (time.time() - total_start) * 1000
        
        gpu_vram = 0
        if torch.cuda.is_available():
            gpu_vram = torch.cuda.memory_allocated() / 1e6

        stats = {
            "cpu_clean_ms": cpu_clean_time,
            "split_ms": split_time,
            "grammar_gpu_ms": gpu_time,
            "formatting_ms": format_time,
            "total_ms": total_time,
            "gpu_vram_mb": gpu_vram,
            "sentence_count": len(sentences)
        }

        return corrected_text, stats

    def process(self, raw_text: str, metadata: dict = None) -> str:
        text, stats = self.process_with_stats(raw_text, metadata)
        
        # Print stats as before to maintain behavior
        if text:
            print("\n🔍 Latency Breakdown:")
            print(f" • CPU Clean:      {stats['cpu_clean_ms']:.2f} ms")
            print(f" • Split Sentences:{stats['split_ms']:.2f} ms")
            print(f" • Grammar GPU:    {stats['grammar_gpu_ms']:.2f} ms")
            print(f" • Formatting:     {stats['formatting_ms']:.2f} ms")
            print(f" => TOTAL:         {stats['total_ms']:.2f} ms")
            if stats['gpu_vram_mb'] > 0:
                print(f"GPU VRAM Used:     {stats['gpu_vram_mb']:.1f} MB\n")
                
        return text

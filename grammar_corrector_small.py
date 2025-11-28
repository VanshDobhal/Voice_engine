# core/grammar_corrector_small.py

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


class GrammarCorrectorSmall:
    """
    GPU-optimized small grammar corrector for dictation:
    - Uses dayyanj/dj-ai-asr-grammar-corrector-small (T5-small style)
    - Runs ALL sentences in a single or few batched passes
    - Supports CUDA + half precision where available
    """

    def __init__(self):
        model_id = "dayyanj/dj-ai-asr-grammar-corrector-small"
        print(f"[Grammar] Loading grammar-correction model '{model_id}' on CUDA if available...")

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print("[Grammar] Device:", self.device)

        # Tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id,
            use_fast=True,
        )

        # Model (no torch.load vulnerability because this repo ships safetensors)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_id)

        if self.device == "cuda":
            # Move to GPU + fp16 for speed
            self.model.to(self.device)
            self.model.half()

        self.model.eval()

        # Safe batch size for 6GB VRAM (RTX 3050). On 4060 this will be ultra fast.
        self.max_batch_size = 16
        self.max_length = 256

    def _correct_batch(self, batch_sentences):
        """
        Internal: run a single batched generate() on a list of sentences.
        """
        if not batch_sentences:
            return []

        # Tokenize as a batch
        encoded = self.tokenizer(
            batch_sentences,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length,
        ).to(self.device)

        with torch.no_grad():
            generated = self.model.generate(
                **encoded,
                max_length=self.max_length,
                num_beams=1,      # beam=1 for speed, we already do heavy cleaning before
                do_sample=False,
            )

        decoded = self.tokenizer.batch_decode(generated, skip_special_tokens=True)
        return [d.strip() for d in decoded]

    def correct_batch(self, sentences):
        """
        Public API: takes a LIST of sentences and returns a LIST of corrected sentences.
        - Handles batching internally.
        - Keeps order stable.
        """
        if not sentences:
            return []

        # Filter out trivial ones early
        cleaned = []
        idx_map = []  # map from filtered index → original index
        for i, s in enumerate(sentences):
            s = (s or "").strip()
            if len(s.split()) < 2:
                cleaned.append(s)
                idx_map.append(i)
            else:
                cleaned.append(s)
                idx_map.append(i)

        # Now run in fixed-size batches
        outputs = [None] * len(cleaned)
        n = len(cleaned)

        for start in range(0, n, self.max_batch_size):
            end = min(start + self.max_batch_size, n)
            batch = cleaned[start:end]

            # Tiny optimization: if batch sentence is too short, just echo
            long_mask = [len(s.split()) >= 2 for s in batch]
            to_run = [s for s, m in zip(batch, long_mask) if m]

            if to_run:
                corrected = self._correct_batch(to_run)
            else:
                corrected = []

            # Reassemble according to mask
            corr_idx = 0
            for i_local, m in enumerate(long_mask):
                if m:
                    outputs[start + i_local] = corrected[corr_idx]
                    corr_idx += 1
                else:
                    outputs[start + i_local] = batch[i_local]

        return outputs

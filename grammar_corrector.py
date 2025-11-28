# core/grammar_corrector.py

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

class GrammarCorrector:
    """
    GPU-optimized grammar correction using T5-base with safetensors.
    Tuned for low latency:
    - Greedy decoding (no heavy beam search)
    - FP16 on CUDA
    - Early exit for tiny inputs
    """

    def __init__(self):
        model_name = "vennify/t5-base-grammar-correction"
        print("[Grammar] Loading T5-base grammar model on CUDA (latency-optimized)...")

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU NOT AVAILABLE!")

        self.device = "cuda"

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            model_name,
            use_safetensors=True
        ).to(self.device).half()

        print("[DEBUG] GrammarCorrector device:", self.device)

    def correct(self, text: str) -> str:
        text = text.strip()
        if not text:
            return text

        # Very short text? Not worth a full model pass.
        if len(text.split()) < 4:
            return text

        # Truncate absurdly long inputs defensively
        encoded = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=196,  # Smaller cap for latency
        ).to(self.device)

        with torch.no_grad():
            # Greedy decoding for speed: num_beams=1, no sampling
            outputs = self.model.generate(
                **encoded,
                max_length=196,
                num_beams=1,
                do_sample=False,
                early_stopping=True,
            )

        corrected = self.tokenizer.decode(outputs[0], skip_special_tokens=True).strip()

        if corrected and corrected[-1] not in ".?!":
            corrected += "."

        return corrected

import re
import spacy

class ClauseSplitter:
    def __init__(self):
        print("[NLP] Loading Clause Splitter (Spacy)...")
        try:
            self.nlp = spacy.load("en_core_web_sm", disable=["ner", "textcat"])
        except OSError:
            from spacy.cli import download
            download("en_core_web_sm")
            self.nlp = spacy.load("en_core_web_sm", disable=["ner", "textcat"])

        # Generic spoken self-correction markers
        self.correction_markers = [
            "wait no",
            "no that's not",
            "i mean",
            "what i mean is",
            "actually",
            "let me think",
            "sorry",
            "right",
            "okay but",
            "well",
        ]

    def split_long_sentences(self, text: str) -> str:
        if not text or len(text.split()) < 10:
            return text

        # Normalize multiple spaces
        text = re.sub(r"\s+", " ", text).strip()

        # 1️⃣ Break on self-correction markers → treat as sentence boundary
        for marker in self.correction_markers:
            pattern = rf"\b{marker}\b"
            text = re.sub(pattern, ". ", text, flags=re.IGNORECASE)

        # 2️⃣ Use Spacy sentence parser with improved boundaries
        doc = self.nlp(text)

        sentences = []
        for sent in doc.sents:
            s = sent.text.strip()
            if len(s.split()) == 0:
                continue

            # Ensure sentence ends with punctuation (light)
            if s[-1] not in ".?!":
                s += "."
            sentences.append(s)

        # 3️⃣ Remove duplicate spaces and ensure proper formatting
        final = " ".join(sentences)
        final = re.sub(r"\s+", " ", final).strip()

        return final

# core/tone_formatter.py

import re
import spacy

class ToneFormatter:
    """
    Professional tone upgrade:
    - Remove hedging & weak speech
    - Expand contractions
    - Improve confidence & clarity
    - Debug message to confirm correct file is loaded
    """

    def __init__(self):
        print("[DEBUG] NEW ToneFormatter Loaded")

        self.mode = "neutral"
        try:
            self.nlp = spacy.load("en_core_web_sm", disable=["ner", "textcat"])
        except OSError:
            from spacy.cli import download
            download("en_core_web_sm")
            self.nlp = spacy.load("en_core_web_sm", disable=["ner", "textcat"])

        self.professional_remove = [
            r"\bi think\b",
            r"\bi guess\b",
            r"\bmaybe\b",
            r"\bkind of\b",
            r"\bsort of\b",
            r"\ba bit\b",
            r"\bto be honest\b",
            r"\byeah\b",
            r"\bokay\b",
            r"\bum\b",
            r"\buh\b",
            r"\bwell\b",
            r"\ball so\b",
            r"\blet me think\b",
            r"\bhonestly\b",
            r"\blike\b",
            r"\band also\b"
        ]

        self.slang_map = {
            r"\bgonna\b": "going to",
            r"\bwanna\b": "want to",
            r"\bgotta\b": "have to",
            r"\b(cos|cuz|cause)\b": "because",
            r"\bkinda\b": "somewhat",
            r"\bdunno\b": "do not know",
        }

    def set_mode(self, mode: str):
        self.mode = mode.lower() if mode.lower() in ["neutral", "formal", "casual", "concise"] else "neutral"

    def process(self, text: str) -> str:
        if not text or self.mode in ["neutral", "casual"]:
            return text

        if self.mode == "concise":
            return self._concise(text)

        if self.mode == "formal":
            text = self._make_formal(text)
            text = self._professional_fix(text)
            text = self._sentence_caps(text)
            text = self._final_clean(text)
            return text

        return text

    def _concise(self, text: str) -> str:
        for patt in self.professional_remove:
            text = re.sub(patt, "", text, flags=re.IGNORECASE)
        return self._final_clean(text)

    def _make_formal(self, text: str) -> str:
        for pattern, repl in self.slang_map.items():
            text = re.sub(pattern, repl, text, flags=re.IGNORECASE)

        doc = self.nlp(text)
        new_tokens = []

        for token in doc:
            w = token.text_with_ws

            if token.text == "n't":
                w = " not" + token.whitespace_
            elif token.text.lower() == "'re":
                w = " are" + token.whitespace_
            elif token.text.lower() == "'m":
                w = " am" + token.whitespace_
            elif token.text.lower() == "'ll":
                w = " will" + token.whitespace_
            elif token.text.lower() == "'ve":
                w = " have" + token.whitespace_
            elif token.text.lower() == "'d":
                w = " would" + token.whitespace_
            elif token.text.lower() == "'s" and token.lemma_ == "be":
                w = " is" + token.whitespace_

            new_tokens.append(w)

        return "".join(new_tokens)

    def _professional_fix(self, text: str) -> str:
        for patt in self.professional_remove:
            text = re.sub(patt, "", text, flags=re.IGNORECASE)

        text = re.sub(r"\bnot really ready\b", "not fully prepared", text, flags=re.IGNORECASE)

        return text

    def _sentence_caps(self, text: str) -> str:
        sentences = re.split(r'(?<=[.!?])\s+', text)
        result = []
        for s in sentences:
            s = s.strip()
            if not s:
                continue
            if s[0].islower():
                s = s[0].upper() + s[1:]
            result.append(s)
        return " ".join(result)

    def _final_clean(self, text: str) -> str:
        text = re.sub(r"\s+", " ", text).strip()
        return text

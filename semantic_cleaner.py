import re
import spacy

class SemanticCleaner:
    """
    Removes self-cancelled or contradicted clauses:
    - 'I think...' → later replaced by strong statement
    - 'wait no / actually no' overrides previous clause
    """

    def __init__(self):
        try:
            self.nlp = spacy.load("en_core_web_sm", disable=["ner", "textcat"])
        except OSError:
            from spacy.cli import download
            download("en_core_web_sm")
            self.nlp = spacy.load("en_core_web_sm", disable=["ner", "textcat"])

        self.negation_markers = [
            "wait no",
            "no that's not",
            "that's not what i meant",
            "actually no",
            "let me correct that",
            "what i mean is"
        ]

        self.weak_softeners = [
            "i think",
            "maybe",
            "kind of",
            "sort of",
            "a bit",
            "i guess",
        ]

    def clean(self, text: str) -> str:
        text = text.lower()

        # Rule 1: If a negation marker exists later, remove earlier weak clause
        for marker in self.negation_markers:
            if marker in text:
                idx = text.index(marker)
                before = text[:idx]

                # Remove soft / speculative segments before the correction
                for weak in self.weak_softeners:
                    before = re.sub(rf"\b{weak}.*?(?:\.|,|$)", "", before)

                text = before + ". " + text[idx + len(marker):]

        # Rule 2: Normalize whitespace and capitalization lightly (Formatter will finish)
        text = re.sub(r"\s+", " ", text).strip()
        return text

import re

class HinglishFilter:
    """
    Offline Hinglish correction using phonetic mapping and dictionary replacement.
    Maps common English hallucinations to intended Hindi/Hinglish words.
    """

    def __init__(self):
        # Dictionary of English hallucination -> Hinglish target
        # Keys are lowercased.
        self.corrections = {
            "mat lab": "matlab",
            "math lab": "matlab",
            "mud club": "matlab",
            "scene car high": "scene kya hai",
            "scene car hay": "scene kya hai",
            "kya": "kya", # If it actually recognizes it
            "hai": "hai",
            "bhai": "bhai",
            "buy": "bhai", # Context dependent, risky but requested
            "chal": "chal",
            "chalo": "chalo",
            "take a": "theek hai", # "take a" -> "theek hai" (common confusion)
            "tick high": "theek hai",
            "thick high": "theek hai",
            "array yar": "are yaar",
            "are you": "are yaar", # Contextual? Maybe too aggressive.
            "bus": "bas", # "bus" -> "bas" (enough)
            "boss": "bas",
            "han": "haan",
            "hun": "haan",
            "acha": "achha",
            "archer": "achha",
        }
        
        # Compile regex for fast replacement
        # Sort by length descending to match longest phrases first
        self.patterns = sorted(self.corrections.keys(), key=len, reverse=True)
        self.regex = re.compile(r"\b(" + "|".join(map(re.escape, self.patterns)) + r")\b", re.IGNORECASE)

    def replace_hinglish(self, text: str) -> str:
        def replace(match):
            return self.corrections[match.group(0).lower()]
        
        return self.regex.sub(replace, text)

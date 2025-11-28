import re

class NoiseFilter:
    """
    Filters out low-confidence words and non-English noise.
    Uses:
    - Vosk word confidence scores (if available)
    - Basic English phonotactics/heuristics
    - Common word list
    """

    def __init__(self):
        # A small set of very common English words to always keep if confidence is decent
        self.common_words = {
            "the", "be", "to", "of", "and", "a", "in", "that", "have", "i",
            "it", "for", "not", "on", "with", "he", "as", "you", "do", "at",
            "this", "but", "his", "by", "from", "they", "we", "say", "her",
            "she", "or", "an", "will", "my", "one", "all", "would", "there",
            "their", "what", "so", "up", "out", "if", "about", "who", "get",
            "which", "go", "me", "when", "make", "can", "like", "time", "no",
            "just", "him", "know", "take", "people", "into", "year", "your",
            "good", "some", "could", "them", "see", "other", "than", "then",
            "now", "look", "only", "come", "its", "over", "think", "also",
            "back", "after", "use", "two", "how", "our", "work", "first",
            "well", "way", "even", "new", "want", "because", "any", "these",
            "give", "day", "most", "us", "is", "are", "was", "were", "has",
            "had", "been", "hey", "hi", "hello", "okay", "ok", "yes", "yeah",
            "please", "thanks", "thank", "stop", "start", "open", "close",
            "delete", "save", "run", "check", "matlab"
        }
        self.min_conf_threshold = 0.4  # Drop if confidence < 0.4
        self.strict_conf_threshold = 0.8 # Trust blindly if > 0.8

    def filter_noise(self, text: str, metadata: dict = None) -> str:
        """
        Filters words based on confidence and validity.
        """
        if not text:
            return ""

        # If no metadata (e.g. testing), just return text or do basic heuristic
        if not metadata or "result" not in metadata:
            return text

        words = metadata.get("result", [])
        if not words:
            # Fallback if result is empty but text exists (shouldn't happen with Vosk usually)
            return text

        filtered_words = []
        
        for w in words:
            word_text = w.get("word", "")
            conf = w.get("conf", 1.0)
            
            if not word_text:
                continue

            # 1. High confidence -> Keep
            if conf >= self.strict_conf_threshold:
                filtered_words.append(word_text)
                continue

            # 2. Low confidence -> Check validity
            if conf < self.min_conf_threshold:
                # Very low confidence. Only keep if it's a super common word 
                # AND not a short noise-like token (unless it's "a" or "i")
                if word_text.lower() in self.common_words:
                     filtered_words.append(word_text)
                # Else drop it
                continue
            
            # 3. Medium confidence (0.4 - 0.8)
            # Apply heuristics
            if self._is_valid_english_heuristic(word_text):
                filtered_words.append(word_text)
            else:
                # Drop suspicious word
                pass

        return " ".join(filtered_words)

    def _is_valid_english_heuristic(self, word: str) -> bool:
        # Basic phonotactics / heuristics
        if len(word) == 1 and word.lower() not in ["a", "i"]:
            return False # Single letters other than a/I are usually noise
        
        # Check for unusual consonant clusters (simplified)
        if re.search(r"[bcdfghjklmnpqrstvwxyz]{5,}", word.lower()):
            return False
            
        return True

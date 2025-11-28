# core/repetition_filter.py
import re
import string

class RepetitionFilter:
    """
    Collapses immediate word repetitions and n-gram repetitions.
    Handles punctuation and fillers between repetitions.
    """

    def remove_repetition(self, text: str) -> str:
        if not text:
            return text

        # 1. Regex-based immediate word repetition removal
        # Matches "word word", "word, word", "word... word"
        # \b(\w+)\b : Capture a word
        # (?:[\s,.…]+) : Non-capturing group for separator (space, comma, dot, ellipsis)
        # \1 : Match the same word again
        # We replace with just the word (and maybe one space if needed, but let's just keep the word and let formatter fix spacing)
        # Actually, if we have "word, word", we want "word".
        
        # Loop until no more changes to catch "word word word" -> "word"
        prev_text = None
        while text != prev_text:
            prev_text = text
            text = re.sub(r'\b(\w+)(?:[\s,.…]+)\1\b', r'\1', text, flags=re.IGNORECASE)

        # 2. Punctuation repetition removal (e.g. ",," -> ",")
        text = re.sub(r'([,.?!])\s*\1+', r'\1', text)

        # 3. N-gram repetition removal (phrase repetition)
        # "I was... I was" -> "I was"
        # We need to tokenize intelligently, stripping punctuation for comparison but keeping it for reconstruction?
        # Easier approach: Sliding window on the string? Or token list with "clean" and "raw" versions.
        
        # Simple tokenization that preserves punctuation for reconstruction is hard.
        # Let's try to clean the text of punctuation for the check, but that messes up reconstruction.
        
        # Alternative: Regex for phrases?
        # r'(\b\w+(?:\s+\w+){1,3})\s+\1' matches repeated 2-4 word phrases separated by space.
        # We need to allow punctuation in between.
        
        # Let's try a regex approach for n-grams (2 to 4 words)
        # Pattern: (phrase) separator (phrase)
        # Phrase = word space word ...
        
        for n in range(4, 1, -1):
            # Construct regex for n words repeated
            # (\b\w+(?:[\s,.…]+)\w+...)
            # This is getting complex to generate dynamically.
            
            # Let's stick to the token approach but be smarter about "clean" tokens.
            pass

        # Improved Token-based N-gram removal
        # We split by whitespace, but we also store a "normalized" version of each token (lowercase, no punctuation)
        tokens = text.split()
        if len(tokens) < 4:
            return text
            
        norm_tokens = [re.sub(r'[^\w]', '', t).lower() for t in tokens]
        
        cleaned_indices = set()
        i = 0
        while i < len(tokens):
            matched = False
            # Check 4-gram down to 2-gram
            for n in range(4, 1, -1):
                if i + 2*n <= len(tokens):
                    chunk1 = norm_tokens[i:i+n]
                    chunk2 = norm_tokens[i+n:i+2*n]
                    
                    # Check if chunks are identical (ignoring punctuation/case)
                    if chunk1 == chunk2:
                        # Found repetition!
                        # Mark the SECOND chunk for deletion (indices i+n to i+2*n)
                        for k in range(i+n, i+2*n):
                            cleaned_indices.add(k)
                        
                        i += 2*n # Skip past this repetition
                        matched = True
                        break
            
            if not matched:
                i += 1
        
        # Reconstruct text
        result_tokens = [t for idx, t in enumerate(tokens) if idx not in cleaned_indices]
        text = " ".join(result_tokens)
        
        # Final cleanup of double spaces or weird punctuation left behind
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text


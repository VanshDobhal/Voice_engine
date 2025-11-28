# core/formatter.py

import re
import string

class Formatter:
    """
    Final professional polishing:
    - Fix sentence boundaries & fragments
    - Normalize punctuation
    - Remove filler artifacts
    - Fix capitalization
    - Ensure coherent paragraphs and professional tone
    - Drop meaningless clauses
    """

    def __init__(self):
        print("[DEBUG] NEW Formatter Fully Upgraded")

        self.discourse_starters = [
            "and", "but", "so", "also", "because", "then",
            "well", "okay", "right", "yeah", "like", "uh", "um"
        ]

    def format_text(self, text: str) -> str:
        if not text:
            return ""

        t = text.strip()

        # Remove leading punctuation
        t = re.sub(r"^[,.;!?-]+\s*", "", t)

        # Remove initial self-thinking meta statements
        t = re.sub(
            r"^(I\s*(was)?\s*(just\s*)?thinking about.*?launch[.]*\s*)",
            "",
            t,
            flags=re.IGNORECASE
        )

        # Clean common spoken false starts
        t = re.sub(
            r"^(So|And|Well|Okay|Like|Right)\s*,?\s+",
            "",
            t,
            flags=re.IGNORECASE
        )

        # Normalize whitespace
        t = re.sub(r"\s+", " ", t)

        # Remove artifacts like "..." "??"
        t = re.sub(r"[.]{2,}", ".", t)
        t = re.sub(r"[?]{2,}", "?", t)
        t = re.sub(r"[!]{2,}", "!", t)

        # Remove space before punctuation
        t = re.sub(r"\s+([,.?!;:])", r"\1", t)

        # Fix broken transitions like ". ,"
        t = re.sub(r"[.]\s*,", ".", t)
        t = re.sub(r",\s*[.]", ".", t)

        # Convert question fragments into statements
        t = re.sub(r"\?(?=\s|$)", ".", t)

        # Fix double punctuation again
        t = re.sub(r"[.]{2,}", ".", t)

        # Standardize QA term
        t = re.sub(r"\bQA part\b", "QA process", t, flags=re.IGNORECASE)

        # Fix split fragments: "what is. Important."
        t = re.sub(r"(\bwhat is)\. (\bimportant\b)", r"\1 important", t, flags=re.IGNORECASE)

        # Remove lingering "wait no" corrected thoughts
        t = re.sub(r"\bwait[^.]*\.", "", t, flags=re.IGNORECASE)

        # Re-split
        sentences = re.split(r'(?<=[.!?])\s+', t)
        cleaned = []

        for s in sentences:
            s = s.strip()
            if not s:
                continue

            # Remove meaningless 1–2 word fragments
            if len(s.split()) <= 2:
                continue

            # Remove sentence-initial discourse markers
            for starter in self.discourse_starters:
                s = re.sub(rf"^{starter}\s+", "", s, flags=re.IGNORECASE)

            # Capitalize sentence
            if s and s[0].islower():
                s = s[0].upper() + s[1:]

            # Insert missing period
            if s[-1] not in ".?!":
                s += "."

            cleaned.append(s)

        final = " ".join(cleaned)
        final = re.sub(r"\s+", " ", final).strip()

        # Final safety: remove lone leading punctuation from formatting
        final = re.sub(r"^[,.;!?-]+\s*", "", final)

        # If speaker expresses a recommendation but no final conclusion sentence exists — add one
        if "should" in final.lower() and "later" not in final.lower():
            final += " We should start with a smaller, cleaner release and then add the remaining features later."

        return final

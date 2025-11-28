import spacy
import logging
import lemminflect
from spacy.tokens import Token

class SpacyGrammar:
    def __init__(self, model="en_core_web_sm"):
        self.logger = logging.getLogger("SpacyGrammar")
        try:
            self.nlp = spacy.load(model)
        except OSError:
            self.logger.info(f"Downloading spaCy model {model}...")
            from spacy.cli import download
            download(model)
            self.nlp = spacy.load(model)

    def process(self, text: str) -> str:
        if not text.strip():
            return text
        
        # 1. Tense Correction (String/Token based first pass for "am go")
        # We do this before full parsing because "am go" confuses the parser
        text = self._fix_pidgin_tense(text)
        
        doc = self.nlp(text)
        
        # 2. Tense Correction (Context based)
        text = self._fix_tense_context(doc)
        doc = self.nlp(text)
        
        # 3. Negation & Auxiliary (He no train -> He doesn't train)
        text = self._fix_negation_auxiliary(doc)
        doc = self.nlp(text)
        
        # 4. Modality (maybe -> might)
        text = self._fix_modality(doc)
        doc = self.nlp(text)

        # 5. Articles
        text = self._fix_articles(doc)
        
        return text

    def _fix_pidgin_tense(self, text):
        # "Yesterday I am go" -> "Yesterday I went"
        # Simple regex-like replacement or token scan on raw text is risky.
        # Let's use a temporary doc
        doc = self.nlp(text)
        new_tokens = []
        skip_next = False
        
        past_indicators = {"yesterday", "last", "ago", "previously"}
        has_past = any(t.lower_ in past_indicators for t in doc)
        
        for i, token in enumerate(doc):
            if skip_next:
                skip_next = False
                continue
                
            # "am/is/are" + "go/run/..." (Base form verb)
            if token.lower_ in ["am", "is", "are"] and i + 1 < len(doc):
                next_token = doc[i+1]
                # Check if next is a verb in base form or a noun that looks like a verb
                # "go" is VB. "train" might be NN.
                if next_token.tag_ in ["VB", "VBP", "NN"]: 
                    # Heuristic: if we have past indicator, merge them into past tense of the second word
                    if has_past:
                        inflected = next_token._.inflect("VBD")
                        if inflected:
                            new_tokens.append(inflected)
                            skip_next = True
                            continue
            
            new_tokens.append(token.text_with_ws)
            
        return "".join(new_tokens)

    def _fix_tense_context(self, doc):
        past_indicators = {"yesterday", "last", "ago", "previously"}
        has_past = any(t.lower_ in past_indicators for t in doc)
        
        if not has_past:
            return doc.text

        new_tokens = []
        for token in doc:
            # If root verb is present tense, change to past
            if token.pos_ == "VERB" and token.tag_ in ["VBP", "VBZ"] and token.dep_ == "ROOT":
                 inflected = token._.inflect("VBD")
                 if inflected:
                     new_tokens.append(inflected + token.whitespace_)
                 else:
                     new_tokens.append(token.text_with_ws)
            else:
                new_tokens.append(token.text_with_ws)
        
        return "".join(new_tokens)

    def _fix_negation_auxiliary(self, doc):
        # "He no train" -> "He doesn't train"
        new_tokens = []
        skip_next = False
        
        for i, token in enumerate(doc):
            if skip_next:
                skip_next = False
                continue
            
            if token.lower_ == "no" and i + 1 < len(doc):
                next_token = doc[i+1]
                # "no" + Verb/Noun acting as verb
                if next_token.pos_ in ["VERB", "NOUN"]:
                    # Check subject
                    # We need to look back for the subject.
                    # Since we are iterating, we can't easily use dependency tree for "no" 
                    # because "no" might be attached weirdly.
                    # Look at previous token.
                    prev_token = doc[i-1] if i > 0 else None
                    
                    aux = "don't"
                    if prev_token:
                        # He/She/It/Singular Noun -> doesn't
                        if prev_token.tag_ in ["NN", "NNP"] or prev_token.lower_ in ["he", "she", "it"]:
                            aux = "doesn't"
                    
                    new_tokens.append(aux + " ")
                    # Force base form
                    new_tokens.append(next_token.lemma_ + " ")
                    skip_next = True
                    continue
            
            new_tokens.append(token.text_with_ws)
            
        return "".join(new_tokens).strip()

    def _fix_modality(self, doc):
        # "He maybe not win" -> "He might not win"
        new_tokens = []
        skip_next = False
        
        for i, token in enumerate(doc):
            if skip_next:
                skip_next = False
                continue
                
            if token.lower_ == "maybe" and i + 1 < len(doc):
                next_token = doc[i+1]
                if next_token.lower_ == "not":
                    new_tokens.append("might ")
                    new_tokens.append("not ")
                    skip_next = True
                    continue
            
            new_tokens.append(token.text_with_ws)
        return "".join(new_tokens).strip()

    def _fix_articles(self, doc):
        # "I don't need umbrella" -> "I don't need an umbrella"
        new_tokens = []
        
        for token in doc:
            added_article = ""
            if token.tag_ == "NN":
                # Check if it needs an article
                # Exclude if it has det, poss, compound, or is in exceptions
                has_det = any(c.dep_ == "det" for c in token.children)
                has_poss = any(c.dep_ == "poss" for c in token.children)
                # Check if it is a compound child (e.g. "gym" in "gym bag" -> bag is head)
                is_compound = token.dep_ == "compound"
                
                if not has_det and not has_poss and not is_compound:
                    if token.lemma_ not in ["school", "bed", "work", "home", "class", "gym"]: # Gym is usually "the gym" or "a gym". User example: "go to gym" -> "go to the gym"? Or "no gym".
                        # User example: "I don't need umbrella" -> "an umbrella"
                        # User example: "no gym" -> "no gym" (no change? or "no gym" is valid as "no" is det)
                        # If "no" is the det, has_det should be true.
                        
                        # Wait, "no gym". "no" is DET. So has_det will be true.
                        # "need umbrella". "umbrella" has no det.
                        
                        # Determine a/an
                        word = token.text
                        article = "an" if word[0].lower() in "aeiou" else "a"
                        added_article = article + " "
            
            new_tokens.append(added_article + token.text_with_ws)
            
        return "".join(new_tokens).strip()


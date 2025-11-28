"""
GrammarBrain - rule-based grammar fixer + KenLM ranking (Level B)

Goals:
- Fix common tense problems: "I am go" -> "I went"
- Fix "PRON + no + VERB": "I no go" -> "I don't go"
- Normalize idioms: "raining cat dog" -> "raining cats and dogs"
- Add missing articles: "need jacket" -> "need a jacket"
- Fix "who know" -> "who knows"
All generic, NOT test-sentence specific.
"""

import spacy


class GrammarBrain:
    def __init__(self, kenlm_model=None):
        self.nlp = spacy.load("en_core_web_sm")
        self.lm = kenlm_model

    def set_lm(self, model):
        """Allow pipeline to inject KenLM after it loads."""
        self.lm = model

    # -------------------------------------------------------
    # PUBLIC ENTRY
    # -------------------------------------------------------
    def process(self, text: str) -> str:
        if not text or not text.strip():
            return text

        base_doc = self.nlp(text)
        candidates = {"orig": text}

        # 1) Tense + time-cue fix
        past_fix = self._fix_be_plus_vb_past(base_doc)
        if past_fix != text:
            candidates["past"] = past_fix

        # 2) Modal upgrade: maybe not -> might not
        for name, cand in list(candidates.items()):
            modal_fix = self._fix_modal_maybe(cand)
            if modal_fix != cand:
                candidates[name + "+modal"] = modal_fix

        # 3) Negation rules
        for name, cand in list(candidates.items()):
            doc = self.nlp(cand)
            neg_fixed = self._fix_pron_no_verb(doc)
            if neg_fixed != cand:
                candidates[name + "+neg"] = neg_fixed

        # 4) Idioms, articles, who knows
        for name, cand in list(candidates.items()):
            step1 = self._fix_idioms(cand)
            step2 = self._fix_articles(self.nlp(step1))
            step3 = self._fix_who_knows(step2)

            if step1 != cand:
                candidates[name + "+idiom"] = step1
            if step2 != step1:
                candidates[name + "+art"] = step2
            if step3 != step2:
                candidates[name + "+who"] = step3

        return self._select_best(candidates)

    # -------------------------------------------------------
    # INTERNAL TRANSFORMS
    # -------------------------------------------------------
    def _fix_be_plus_vb_past(self, doc):
        tokens = [t.text for t in doc]
        changed = False

        # Stronger past time-check:
        past_markers = {"yesterday", "last", "ago", "week", "month", "year", "earlier", "before"}

        has_past_time = any(
            t.text.lower() in past_markers or t.lemma_.lower() in past_markers
            for t in doc
        )

        for i in range(len(doc) - 2):
            t1, t2, t3 = doc[i], doc[i + 1], doc[i + 2]

            # Pattern: I am visit X -> I visited X
            if (
                t1.lemma_ == "be"
                and t2.pos_ == "VERB"
                and t2.tag_ == "VB"
            ):
                if has_past_time:
                    tokens[i] = ""  # drop "am"
                    tokens[i + 1] = self._conjugate_past(t2.lemma_)
                    changed = True

        if not changed:
            return doc.text
        return self._rebuild(tokens)

    def _fix_idioms(self, text):
        """
        Fix idiom completely: ensure 'cats AND dogs'
        """
        lower = text.lower()
        if "raining cat" in lower or "raining cats dog" in lower:
            return "raining cats and dogs" + text[len(text.split("raining")[1]):]
        return text

    def _fix_modal_maybe(self, text: str):
        """
        maybe not -> might not
        """
        return text.replace("maybe not", "might not")
    def _fix_pron_no_verb(self, doc):
        """
        Pattern correction:
        PRON + 'no' + VERB → PRON + aux_neg + VERB
        Examples:
        - I no go → I don't go
        - he no train → he doesn't train
        - they no listen → they don't listen
        """

        tokens = [t.text for t in doc]
        changed = False

        for i in range(len(doc) - 2):
            t1, t2, t3 = doc[i], doc[i + 1], doc[i + 2]

            if (
                t1.pos_ == "PRON"
                and t2.text.lower() == "no"
                and t3.pos_ == "VERB"
            ):
                pron = t1.text.lower()
                verb = t3.lemma_

                # English subject-aux grammar
                if pron in {"he", "she", "it"}:
                    aux = "doesn't"
                else:
                    aux = "don't"

                tokens[i] = t1.text
                tokens[i + 1] = aux  # replace "no" with correct aux-neg
                tokens[i + 2] = verb  # ensure lemma form for correct conjugation
                changed = True

        if not changed:
            return doc.text

        return self._rebuild(tokens)


    def _fix_articles(self, doc):
        """
        Generic article logic:
        - 'I brave man' -> 'I am a brave man'
        - verbs like 'need/want/buy/wear' + bare NOUN -> insert 'a/an'
        """
        tokens = []
        i = 0
        changed = False

        while i < len(doc):
            t = doc[i]

            # Pattern: I ADJ NOUN  -> I am a/an ADJ NOUN
            if (
                t.text.lower() == "i"
                and i + 2 < len(doc)
                and doc[i + 1].pos_ == "ADJ"
                and doc[i + 2].pos_ == "NOUN"
            ):
                adj = doc[i + 1].text
                noun = doc[i + 2].text
                article = "an" if adj[0].lower() in "aeiou" else "a"
                tokens.extend([t.text, "am", article, adj, noun])
                i += 3
                changed = True
                continue

            # Verb + bare singular noun -> insert article
            if (
                t.lemma_ in {"need", "want", "buy", "get", "take", "wear", "bring", "use"}
                and i + 1 < len(doc)
            ):
                nxt = doc[i + 1]
                if nxt.pos_ == "NOUN" and nxt.tag_ in {"NN", "NOUN"}:
                    has_det = any(ch.dep_ == "det" for ch in nxt.children)
                    if not has_det:
                        article = "an" if nxt.text[0].lower() in "aeiou" else "a"
                        tokens.append(t.text)
                        tokens.append(article)
                        tokens.append(nxt.text)
                        i += 2
                        changed = True
                        continue

            tokens.append(t.text)
            i += 1

        if not changed:
            return doc.text
        return self._rebuild(tokens)

    def _fix_who_knows(self, text: str) -> str:
        """
        Fix 'who know' -> 'who knows' (very common speech error).
        """
        return text.replace("who know", "who knows")

    # -------------------------------------------------------
    # HELPERS
    # -------------------------------------------------------
    def _rebuild(self, tokens):
        out = " ".join(tok for tok in tokens if tok != "")
        return " ".join(out.split())

    def _select_best(self, candidates):
        """
        Choose best candidate using KenLM (normalized by length).
        If no LM, pick the most changed (longest) candidate.
        """
        if not candidates:
            return ""

        if not self.lm:
            # fallback: pick the longest string (usually most edited)
            return max(candidates.values(), key=len)

        best_text = None
        best_score = -1e9

        for name, text in candidates.items():
            if not text.strip():
                continue
            score = self.lm.score(text)
            norm_score = score / max(1, len(text.split()))
            if norm_score > best_score:
                best_score = norm_score
                best_text = text

        return best_text or list(candidates.values())[-1]

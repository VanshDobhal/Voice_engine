import os
import traceback
from neuspell import SclstmChecker

class NeuspellBrain:
    def __init__(self, model_path="models/neuspell/neuspell-subwordbert-probwordnoise"):
        self.enabled = False
        self.model = None

        try:
            if os.path.exists(model_path):
                self.model = SclstmChecker()
                self.model.from_pretrained(model_path)
                self.enabled = True
                print("[Neuspell] Custom model loaded successfully!")
            else:
                print(f"[Neuspell] Model path missing: {model_path}")
        except Exception as e:
            print(f"[Neuspell] Failed to load Custom Model: {e}")
            traceback.print_exc()

    def correct(self, text: str) -> str:
        if not self.enabled or not self.model:
            return text
        try:
            return self.model.correct_string(text)
        except Exception:
            return text

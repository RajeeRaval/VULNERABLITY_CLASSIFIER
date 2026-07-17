from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

UNK_TOKEN = "<UNK>"
UNK_ID = 0


class Vocabulary:
    def __init__(self):
        self._token_to_id: Dict[str, int] = {UNK_TOKEN: UNK_ID}
        self._id_to_token: List[str] = [UNK_TOKEN]
        self._frozen = False

    def __len__(self) -> int:
        return len(self._id_to_token)

    @property
    def frozen(self) -> bool:
        return self._frozen

    def freeze(self) -> None:
        """Stop assigning new ids - subsequent unseen tokens map to <UNK>
        instead of growing the vocabulary. Call this once training-set
        vocabulary construction is done, before it's reused for eval/test
        or serialized for later inference.
        """
        self._frozen = True

    def get_id(self, token: str) -> int:
        """Return the id for `token`, assigning a new one if not frozen
        and the token hasn't been seen before. Frozen + unseen -> <UNK>.
        """
        if token in self._token_to_id:
            return self._token_to_id[token]
        if self._frozen:
            return UNK_ID
        new_id = len(self._id_to_token)
        self._token_to_id[token] = new_id
        self._id_to_token.append(token)
        return new_id

    def get_token(self, token_id: int) -> str:
        if 0 <= token_id < len(self._id_to_token):
            return self._id_to_token[token_id]
        return UNK_TOKEN

    def to_dict(self) -> Dict:
        return {"tokens": list(self._id_to_token), "frozen": self._frozen}

    @classmethod
    def from_dict(cls, data: Dict) -> "Vocabulary":
        vocab = cls()
        # tokens[0] is always <UNK> (already present); extend with the rest.
        for token in data["tokens"][1:]:
            vocab._token_to_id[token] = len(vocab._id_to_token)
            vocab._id_to_token.append(token)
        vocab._frozen = data.get("frozen", False)
        return vocab

    def save(self, path: str) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "Vocabulary":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

"""Step 2: find the passages closest in meaning to a question."""

import numpy as np

from pdf_reader import Passage

MODEL_NAME = "BAAI/bge-small-en-v1.5"  # small, free, runs on a normal laptop


class Embedder:
    """Turns text into vectors. Texts with similar meaning get similar vectors."""

    def __init__(self):
        from fastembed import TextEmbedding  # slow to load, so only when needed

        self.model = TextEmbedding(MODEL_NAME)

    def passages(self, texts: list[str]) -> np.ndarray:
        return np.array(list(self.model.embed(texts)))

    def question(self, text: str) -> np.ndarray:
        return next(iter(self.model.query_embed(text)))


def unit(vectors: np.ndarray) -> np.ndarray:
    """Scale each vector to length 1, so a dot product gives cosine similarity."""
    lengths = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.where(lengths == 0, 1, lengths)


class Index:
    """Keeps passages with their vectors and searches them."""

    def __init__(self, passages: list[Passage], embedder):
        if not passages:
            raise ValueError("there is no text to search")
        self.passages = passages
        self.embedder = embedder
        self.vectors = unit(embedder.passages([p.text for p in passages]))

    def search(self, question: str, top: int = 4) -> list[tuple[Passage, float]]:
        """Return the best passages with a similarity score, best first."""
        scores = self.vectors @ unit(self.embedder.question(question))
        best = np.argsort(-scores)[:top]
        return [(self.passages[i], float(scores[i])) for i in best]

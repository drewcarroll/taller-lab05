"""Text-to-vector embedding via model2vec. Outputs 256 normalized floats per text."""

from model2vec import StaticModel

_MODEL_NAME = "minishlab/potion-base-8M"
_model = StaticModel.from_pretrained(_MODEL_NAME)


def get_embedding(text: str) -> list[float]:
    """Embed a single string into 256 floats."""
    return _model.encode(text, normalize_embeddings=True).tolist()


def get_embeddings_batch(texts: list[str]) -> list[list[float]]:
    """Embed a list of strings, one 256-float vector per input, in order."""
    if not texts:
        return []
    return _model.encode(texts, normalize_embeddings=True).tolist()

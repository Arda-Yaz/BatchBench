import os

from .batching import Encoder

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


def load_encoder(cpu_threads: int) -> Encoder:
    # Keep the heavy dependencies out of the injected-encoder path used in CI.
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(cpu_threads)
    model = SentenceTransformer(MODEL, revision=REVISION, device="cpu")

    def encode(texts: list[str]) -> list[list[float]]:
        return model.encode(texts, batch_size=len(texts), show_progress_bar=False).tolist()

    return encode

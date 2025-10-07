# Embeddings Submodule

Generates CLIP embeddings for extracted keyframes.

Config: `config.yml`
- model_name: HF model id (default openai/clip-vit-base-patch32)
- batch_size: image batch size

Output: list of dicts with timestamp, file, embedding (L2-normalized list of floats).

from __future__ import annotations
import os
from typing import List, Dict, Any
import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
import yaml
import numpy as np

def load_embed_config(path: str) -> Dict[str, Any]:
    with open(path,'r',encoding='utf-8') as f:
        return yaml.safe_load(f) or {}


class CLIPEmbedder:
    def __init__(self, cfg: Dict[str, Any]):
        model_name = cfg.get('model_name', 'openai/clip-vit-base-patch32')
        self.model = CLIPModel.from_pretrained(model_name)
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.cfg = cfg
        # Use a torch.device object to satisfy type checking tools
        self.device: torch.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        # Move model to device; cast back for type checkers
        from typing import cast
        self.model = cast(CLIPModel, self.model.to(self.device))  # type: ignore[attr-defined]

    def embed_images(self, image_paths: List[str]) -> np.ndarray:
        embs: List[np.ndarray] = []
        bs = self.cfg.get('batch_size', 16)
        for i in range(0, len(image_paths), bs):
            batch = image_paths[i:i+bs]
            images = [Image.open(p).convert('RGB') for p in batch]
            inputs = self.processor(images=images, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.no_grad():
                feats = self.model.get_image_features(**inputs)
            feats = feats.cpu().numpy()
            # Normalize
            feats = feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-8)
            embs.append(feats)
        return np.vstack(embs) if embs else np.zeros((0, 512), dtype=np.float32)


def generate_clip_embeddings(keyframes: List[Dict[str, Any]], config_path: str | None = None) -> List[Dict[str, Any]]:
    if not keyframes:
        return []
    cfg = load_embed_config(config_path or os.path.join(os.path.dirname(__file__), 'config.yml'))
    embedder = CLIPEmbedder(cfg)
    image_paths = [kf['file'] for kf in keyframes]
    vectors = embedder.embed_images(image_paths)
    output: List[Dict[str, Any]] = []
    emb_dim = vectors.shape[1] if vectors.size else 0
    model_name = cfg.get('model_name', 'openai/clip-vit-base-patch32')
    for kf, vec in zip(keyframes, vectors):
        output.append({
            'timestamp': kf['timestamp'],
            'file': kf['file'],
            'embedding': vec.tolist(),
            'embedding_model': model_name,
            'embedding_dim': emb_dim,
        })
    return output

__all__ = ["generate_clip_embeddings", "load_embed_config"]

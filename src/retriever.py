
import json

import faiss
import numpy as np
import open_clip
import torch
import torch.nn.functional as F
from PIL import Image


class MultimodalRetriever:
  def __init__(
    self,
    model_name="xlm-roberta-base-ViT-B-32",
    pretrained="laion5b_s13b_b90k",
    index_path=None,
    gallery_path=None,
  ):
    self.device = "cuda" if torch.cuda.is_available() else "cpu"

    self.model, _, self.preprocess = open_clip.create_model_and_transforms(
      model_name,
      pretrained=pretrained,
      device=self.device,
    )
    self.model.eval()
    self.tokenizer = open_clip.get_tokenizer(model_name)

    self.index = faiss.read_index(str(index_path))
    with open(gallery_path, encoding="utf-8") as f:
      self.gallery = json.load(f)

  @torch.no_grad()
  def encode_text(self, text):
    tokens = self.tokenizer([text]).to(self.device)
    features = self.model.encode_text(tokens).float()
    return F.normalize(features, dim=-1).cpu().numpy()

  @torch.no_grad()
  def encode_image(self, image_path):
    with Image.open(image_path) as image:
      image_tensor = self.preprocess(image.convert("RGB"))

    batch = image_tensor.unsqueeze(0).to(self.device)
    features = self.model.encode_image(batch).float()
    return F.normalize(features, dim=-1).cpu().numpy()

  def search(self, text=None, image_path=None, alpha=0.7, top_k=5, bundles=None):
    if text and image_path:
      query = (
        alpha * self.encode_text(text)
        + (1 - alpha) * self.encode_image(image_path)
      )
      query /= max(float(np.linalg.norm(query)), 1e-12)
    elif text:
      query = self.encode_text(text)
    elif image_path:
      query = self.encode_image(image_path)
    else:
      return []

    query = np.ascontiguousarray(query, dtype=np.float32)

    # 旧的app.py会走这里，搜索它初始化时传入的MBE图库。
    if bundles is None:
      bundles = [(None, self.index, self.gallery)]

    results = []

    # 接入双库后，同一个查询向量会分别搜索ABO和MBE。
    for dataset, index, gallery in bundles:
      k = min(top_k, index.ntotal)
      if k <= 0:
        continue

      scores, positions = index.search(query, k)

      for position, score in zip(positions[0], scores[0]):
        item = gallery[int(position)].copy()
        item["dataset"] = dataset
        item["score"] = float(score)
        results.append(item)

    results.sort(key=lambda item: item["score"], reverse=True)
    results = results[:top_k]

    for rank, item in enumerate(results, start=1):
      item["rank"] = rank

    return results


import json
import re
import time
from pathlib import Path

import faiss
import gradio as gr

from src.retriever import MultimodalRetriever


PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_TAG = "xlm-roberta-base-ViT-B-32_laion5b_s13b_b90k"
INDEX_ROOT = PROJECT_ROOT / "indexes" / MODEL_TAG
EMBEDDING_ROOT = PROJECT_ROOT / "outputs/embeddings" / MODEL_TAG
IMAGE_ROOT = PROJECT_ROOT / "data/raw/image"

CATEGORY_TERMS = {
  "裤子": r"裤|\b(?:pants|trousers|jeans|joggers?|sweatpants|leggings|shorts)\b",
  "上衣": r"上衣|卫衣|衬衫|外套|t恤|\b(?:t[- ]?shirts?|shirts?|hoodies?|tops?)\b",
  "鞋": r"鞋|\b(?:shoes?|sneakers?|boots?|sandals?)\b",
  "袜子": r"袜|\b(?:socks?|stockings?)\b",
  "连衣裙": r"连衣裙|吊带裙|背带裙|\b(?:dress|dresses)\b",
  "半身裙": r"半身裙|\b(?:skirt|skirts)\b",
}


def extract_category(text):
  matches = [
    category
    for category, pattern in CATEGORY_TERMS.items()
    if re.search(pattern, text, flags=re.IGNORECASE)
  ]
  return matches[0] if len(matches) == 1 else None


def get_product_category(dataset, record, title):
  if dataset == "abo":
    # 从已有商品描述里识别类目，优先使用拼接进去的product_type段
    product_type = re.search(r"\bproduct_type:\s*([^.]+)", title, re.IGNORECASE)
    if product_type:
      category = extract_category(product_type.group(1))
      if category:
        return category

    return extract_category(title)

  # MBE优先使用原始类目，类目太宽泛时再看标题
  metadata = " ".join(record.get(f"doc_cate{i}_name") or "" for i in range(1, 5))

  return extract_category(metadata) or extract_category(title)


# 初始化一次CLIP，同时加载MBE的索引和图库。
mbe_folder = INDEX_ROOT / "mbe"
retriever = MultimodalRetriever(
  index_path=mbe_folder / "image.index",
  gallery_path=mbe_folder / "gallery.json",
)

# ABO共用上面的CLIP，只额外读取它自己的索引和图库。
abo_folder = INDEX_ROOT / "abo"
abo_index = faiss.read_index(str(abo_folder / "image.index"))
with (abo_folder / "gallery.json").open(encoding="utf-8") as f:
  abo_gallery = json.load(f)

bundles = [
  ("abo", abo_index, abo_gallery),
  ("mbe", retriever.index, retriever.gallery),
]

# source_row是建库时保存的原始行号，用它把商品类目补回图库。
for dataset, index, gallery in bundles:
  with (EMBEDDING_ROOT / f"{dataset}_records.json").open(encoding="utf-8") as f:
    records = json.load(f)

  for item in gallery:
    record = records[item["source_row"]]
    title = record.get("doc_title") or item["product_text"]
    item["category"] = get_product_category(dataset, record, title)

  print(f"{dataset.upper()} 已加载{index.ntotal}张候选图", flush=True)


def search_products(query_text, query_image_path, alpha, top_k):
  text = (query_text or "").strip()
  top_k = int(top_k)

  if not text and not query_image_path:
    return [], "请至少输入商品描述，或上传一张查询图片。", ""

  category = extract_category(text)

  time.perf_counter()

  # 两库目前各约千张。先取完整排名，避免先截断再筛类目漏掉商品。
  results = retriever.search(
    text=text or None,
    image_path=query_image_path,
    alpha=alpha,
    top_k=sum(index.ntotal for _, index, _ in bundles),
    bundles=bundles,
  )

  time.perf_counter()

  counts = {
    dataset: sum(item["dataset"] == dataset for item in results)
    for dataset, _, _ in bundles
  }

  category_label = category or "不限"

  # 纯图查询时，用双库合并排名的第一名推断类目
  if not text and query_image_path and results:
    category = results[0]["category"]
    if category:
      category_label = f"{category}(按首位候选)"

  if category:
    results = [item for item in results if item["category"] == category]

  gallery_items = []
  details = []
  for item in results:
    dataset = item["dataset"]
    saved_path = Path(item["local_image_path"])
    folder = IMAGE_ROOT / "mbe" if dataset == "mbe" else IMAGE_ROOT
    image_path = folder / saved_path.name

    if not image_path.is_file():
      image_path = saved_path
      if not image_path.is_file():
        continue

    rank = len(gallery_items) + 1
    title = item["product_text"][:40]
    caption = f"Top {rank} | {dataset.upper()} | {item['score']:.3f} | {title}"
    print(dataset, item["source_row"], saved_path, image_path.resolve(), flush=True)
    gallery_items.append((str(image_path), caption))
    full_text = item["product_text"]
    details.append(f"Top {rank} | {dataset.upper()} | {full_text}")

    if len(gallery_items) == top_k:
      break

  status = (
    f"ABO召回{counts['abo']}·MBE召回{counts['mbe']}·"
    f"类目{category_label}·显示{len(gallery_items)}/{top_k} 张"
  )
  return gallery_items, status, "\n\n".join(details)


with gr.Blocks(title="多模态电商商品检索") as demo:
  gr.Markdown("##多模态电商商品检索")

  with gr.Row():
    with gr.Column(scale=1):
      text_input = gr.Textbox(label="商品描述", placeholder="例如：黑色运动裤")
      image_input = gr.Image(label="查询图片", type="filepath", height=240)
      alpha_slider = gr.Slider(0, 1, value=0.7, step=0.1, label="文本权重（图文搜索）")
      topk_slider = gr.Slider(1, 8, value=4, step=1, label="返回数量")
      search_btn = gr.Button("开始检索", variant="primary")

    with gr.Column(scale=2):
      status_output = gr.Textbox(label="运行状态", interactive=False)
      gallery_output = gr.Gallery(
        label="检索匹配结果",
        columns=4,
        rows=2,
        height=420,
        object_fit="contain",
        allow_preview=False,
      )
      details_output = gr.Textbox(label="商品标题与描述", lines=5, interactive=False)

  search_btn.click(
    fn=lambda: ([], "正在检索...", ""),
    outputs=[gallery_output, status_output, details_output],
    queue=False,
    show_progress="hidden",
  ).then(
    fn=search_products,
    inputs=[text_input, image_input, alpha_slider, topk_slider],
    outputs=[gallery_output, status_output, details_output],
  )

if __name__ == "__main__":
  demo.launch(share=True, theme=gr.themes.Soft())

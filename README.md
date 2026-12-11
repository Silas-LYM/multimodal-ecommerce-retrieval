# 多模态电商商品检索系统

## 在线体验

[打开商品检索演示](https://huggingface.co/spaces/SilasLi/multimodal-ecommerce-retrieval)

想找一条黑色运动裤，可以直接打字搜，也可以传一张照片找相似款。文字和照片可以一起用，默认文字权重是0.7，可以拖动滑块调整。

每次搜索都会查ABO和MBE两个商品库，把结果合在一起排序。页面会显示商品图片、描述，以及它来自哪个库。底层用OpenCLIP提取特征、用FAISS搜索，界面用Gradio搭建。

## 代码和结果在哪

- `notebooks/` 记录了从准备数据、提取特征，到建索引和做评测的过程。
- `outputs/evaluation/` 存放离线评测结果。
- `app.py` 是网页入口。
- `src/retriever.py` 负责商品检索。

## 我遇到的问题

只传一张黑裤子的照片时，前几名曾经混进红靴子和玻璃杯。后来加了一条规则：只传图片时，如果第一名有明确的商品类目，就从第一张图的类目里继续找。那次黑裤子查询的前四条从一条裤子变成了四条裤子。这条规则依赖第一名的类目，第一名猜错时也可能把相关商品筛掉。

## 怎么运行

先在Colab按Notebook准备商品图片、两套FAISS索引、`gallery.json`和对应的 `*_records.json`。这些文件需要放到`app.py`里指定的位置。

文件准备好后，在项目根目录运行：

```bash
pip install -r requirements.txt
python app.py
```

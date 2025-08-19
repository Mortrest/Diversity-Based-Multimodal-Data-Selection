# Multimodal Data Selection (Image–Text)

This repo explores methods for selecting high‑value multimodal (image–text) training data. It is an extension and adaptation of the diversity‑first philosophy introduced in "Diversify and Conquer: Diversity‑Centric Data Selection with Iterative Refinement" ([arXiv:2409.11378](https://arxiv.org/pdf/2409.11378)). 

## Models & Dataset

### Models used for fine-tuning
- CLIP ViT-B/32 (OpenAI) as the primary backbone for image–text representation
- Fine-tuning setup:
  - Randomize and fine-tune the last 2 transformer layers 
  - Train for 10 epochs by default (configurable)
  - AdamW, lr 1e-5, batch size 16–32 (depending on GPU memory)

### Dataset
- Flickr30k (image–text), 31,014 images with 5 human captions per image
- Source: `nlphuji/flickr30k` (parquet conversion)

### Overall pipeline (high-level)
- Embeddings: Encode images and captions with CLIP into a shared space
- Quality metric: Pure CLIPScore for each pair (I, y) using cosine similarity between normalized image/text embeddings; no language-model fluency
- Diversity:
  - kMQ: k-means on multimodal embeddings; allocate budget per cluster; select top-CLIPScore pairs per cluster
  - LSH: hash multimodal embeddings with random projections; allocate across buckets; select high-CLIPScore pairs per bucket
- Selection budget: default 25% of training data (configurable)
- Fine-tuning: Train CLIP (last 2 layers) on the selected subset for 10 epochs

## Quick start
1) Install dependencies
```bash
pip install -r requirements.txt
```

2) Run ‍‍‍‍‍‍
```bash
python experiment.py
```

## Reference
This work builds on and extends the diversity‑centric view of data selection from:
- Diversify and Conquer: Diversity‑Centric Data Selection with Iterative Refinement. ([arXiv:2409.11378](https://arxiv.org/pdf/2409.11378))

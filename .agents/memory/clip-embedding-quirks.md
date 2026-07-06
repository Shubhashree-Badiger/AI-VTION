---
name: CLIP embedding build quirks
description: How to correctly build CLIP image embeddings in this project's installed transformers version, and catalog URL issues.
---

## Rule
Use `model.vision_model(pixel_values=...).pooler_output` → `model.visual_projection(...)` for CLIP image embeddings. Do NOT use `model.get_image_features(**inputs)` — it returns `BaseModelOutputWithPooling` instead of a tensor in the installed transformers version.

**Why:** `get_image_features` API behaviour differs across transformers versions. The installed version returns a model output object rather than a plain tensor, causing `.norm()` to fail at runtime.

**How to apply:** In any script that builds or queries CLIP embeddings:
```python
inp   = processor(images=imgs, return_tensors='pt')
vis   = model.vision_model(pixel_values=inp['pixel_values'])
feat  = model.visual_projection(vis.pooler_output)   # [B, 512]
feat  = feat / feat.norm(dim=-1, keepdim=True)
```

## Catalog URL issues
11 of the original 45 Unsplash photo IDs returned 404. They were replaced with working URLs in `data/catalog.csv` and `data/catalog_enriched.csv`. The build script (`scripts/build_embeddings.py`) also has the fixed CLIP code.

Affected item IDs: 3, 9, 10, 14, 15, 16, 26, 30, 33, 34, 36.

## Embedding files
- `data/embeddings/embeddings.npy` — shape [45, 512], dtype float32, L2-normalised (all norms = 1.0)
- `data/embeddings/item_ids.npy`   — shape [45], dtype int64, catalog item IDs

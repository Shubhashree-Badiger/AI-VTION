---
name: Virtual Try-On project setup
description: Key decisions and gotchas for the AI Virtual Try-On System on Replit.
---

# Virtual Try-On — Setup Notes

## Runtime
- Python 3.11 installed via `installProgrammingLanguage`; all packages via `installLanguagePackages`
- Streamlit on port 5000 (webview); FastAPI at port 8000 (optional, not in main workflow)

## Embedding store
- CLIP embeddings are NOT pre-computed; `data/embeddings/catalog_embeddings.pkl` is absent on fresh clone
- Similarity search, personalisation, and outfit builder silently degrade until embeddings exist
- Run `python scripts/build_catalog.py` to populate — this is Task #2

**Why:** CLIP model download + inference for 45 items takes several minutes on CPU; not suitable for workflow startup.

**How to apply:** If a future task touches recommendations, check whether the .pkl exists first.

## Embedding fallback rules
- Missing embeddings are SKIPPED (not zero/random) — `batch_embed_catalog` now omits failures
- Like/dislike buttons in Streamlit and FastAPI API both guard `emb is not None` before calling `record_like/dislike`
- This prevents a zero preference vector from corrupting personalised rankings

## Outfit Builder state
- Cached outfits (`st.session_state["ob_outfits"]`) are invalidated when `ob_anchor_id` changes
- This prevents stale outfits showing for a different selected anchor

## Security
- XSRF protection is ENABLED in `.streamlit/config.toml`
- FastAPI CORS is restricted to localhost:5000 and *.replit.dev / *.repl.co origins
- Do NOT widen CORS to `allow_origins=["*"]` for deployed environments

## Try-on engine
- Primary path: `gradio_client` → `Nymbo/Virtual-Try-On` HuggingFace Space (GPU on HF)
- Fallback: PIL alpha-composite overlay (instant, not photorealistic)
- HF Space call takes ~30 s; display a spinner

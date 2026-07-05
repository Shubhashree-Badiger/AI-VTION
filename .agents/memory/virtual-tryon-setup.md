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

## Try-on composite coordinate rule (critical)
Body metadata pixel coords MUST be derived from the already-resized image, not the original upload.
`run_tryon()` calls `_prepare_image()` first (max_dim=768), then re-projects normalised landmarks onto the resized dimensions inside the fallback path. Never pass `pose_result.body_metadata` (computed pre-resize in app.py) directly into `_landmark_guided_composite`.

**Why:** Landmarks are normalised [0,1]; the pixel projection depends on image size. A 2000px upload resizes to 768px — body_metadata from the original would place garments at 2.6x the correct position.

## MediaPipe API — Tasks only (critical)
MediaPipe ≥ 0.10.x (confirmed 0.10.35) has NO `solutions` namespace — only `mediapipe.tasks`.
Use `mediapipe.tasks.python.vision.PoseLandmarker` and `ImageSegmenter`.
Both require downloading `.task`/`.tflite` model files from Google CDN; they are cached to `data/models/` on first call.
Landmark list format: `result.pose_landmarks[0]` (list of NormalizedLandmark, same indices as old solutions API).
Segmentation: `result.confidence_masks[1]` = person confidence (index 0 = background).

## Pose failure must not hard-block try-on
If `detect_pose` returns `is_valid=False` (API error, low confidence, or no person), app.py should warn and set `pose=None` — the try-on continues with fixed-ratio composite. Never call `st.stop()` on pose failure.

## Phase 2 (blueprint) — EnhancedPreprocessor
Full EnhancedPreprocessor class in modules/preprocessing.py with 4 methods:
- `detect_pose(image)` → (landmarks, confidence) — Tasks API
- `validate_input(landmarks, confidence, threshold=0.45)` → (bool, message)
- `extract_body_metadata(landmarks, image_size)` → pixel-space anchor dict (shoulder_center, hip_center, body_type)
- `segment_person(image)` → uint8 mask 0/255 via MediaPipe ImageSegmenter (Tasks API)

## libGL system dependency
`libGL` must be installed as a system dep (via installSystemDependencies) for mediapipe/opencv to work on Replit NixOS.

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

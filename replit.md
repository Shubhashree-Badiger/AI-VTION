# AI-Powered Virtual Try-On System

## Project Overview

An end-to-end AI application that lets users digitally try on clothing using a photograph, and receive intelligent personalised fashion recommendations.

### Core Features
- **Virtual Try-On**: Upload a person photo + garment image → get a realistic composite showing the garment on the person (powered by OOTDiffusion via HuggingFace Spaces)
- **Smart Recommendations**: Visually similar garments found using CLIP embeddings + cosine similarity
- **Personalisation**: Per-user preference profiles updated from like/dislike feedback
- **Outfit Builder**: Complete outfit suggestions using colour-compatibility and style-compatibility rules
- **Garment Analysis**: Automatic colour palette, style, and pattern classification (zero-shot CLIP)

### Tech Stack
| Layer | Tool |
|---|---|
| Frontend | Streamlit |
| REST API | FastAPI |
| Try-On Model | OOTDiffusion (via HuggingFace Spaces / gradio_client) |
| Pose Detection | MediaPipe |
| Visual Embeddings | OpenAI CLIP ViT-B/32 (transformers) |
| Colour Extraction | K-Means clustering (scikit-learn) |
| Similarity Search | Cosine similarity (NumPy) |
| Data | Fashion Product Images (Kaggle) — curated 45-item sample |

## Running the App

The Streamlit UI runs on port 5000:
```
streamlit run app.py
```

To also run the FastAPI backend (optional, port 8000):
```
uvicorn api.main:app --reload --port 8000
```

To pre-compute catalog embeddings (run once):
```
python scripts/build_catalog.py
```

## Project Structure

```
├── app.py                      # Main Streamlit application
├── modules/
│   ├── preprocessing.py        # MediaPipe pose detection & validation
│   ├── tryon_engine.py         # OOTDiffusion wrapper (HF Space)
│   ├── feature_extraction.py   # CLIP embeddings + zero-shot classification
│   ├── color_analysis.py       # K-Means colour palette extraction
│   └── recommendation.py       # Similarity search, personalisation, outfit gen
├── api/
│   └── main.py                 # FastAPI REST API
├── utils/
│   └── image_utils.py          # Shared image helpers
├── data/
│   ├── catalog.csv             # 45-item garment catalog
│   ├── embeddings/             # Cached CLIP embeddings (auto-generated)
│   └── user_profiles/          # Per-user JSON preference profiles
└── scripts/
    └── build_catalog.py        # Pre-compute catalog embeddings
```

## User Preferences

- Keep the existing project structure — do not restructure or migrate
- Maintain the dark fashion-themed UI (black/gold palette)
- The recommendation engine is the original contribution — do not replace it with external services

"""
backend.app.services.recommendation
=====================================
Full AI recommendation pipeline:

    CandidateGenerator  →  DiversityFilter  →  RecommendationRanker
           ↓                                          ↓
    UserPreferenceModel                     RecommendationExplainer
                         ↓
                  RecommendationEngine  (single entry point)
"""

from .candidate_generation import CandidateGenerator
from .diversity_filter import DiversityFilter
from .personalization import UserPreferenceModel
from .ranking import RecommendationRanker
from .explainer import RecommendationExplainer
from .engine import RecommendationEngine

__all__ = [
    "CandidateGenerator",
    "DiversityFilter",
    "UserPreferenceModel",
    "RecommendationRanker",
    "RecommendationExplainer",
    "RecommendationEngine",
]

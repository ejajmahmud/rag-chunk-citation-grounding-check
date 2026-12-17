"""RAG Chunk Citation Grounding Check: sentence-level entailment and numeric verification."""
from .core import (
    CitationGroundingError,
    ClaimVerification,
    GroundingReport,
    extract_citations,
    split_sentences,
    verify_rag_citations,
)

__version__ = "0.1.0"
__all__ = [
    "CitationGroundingError",
    "ClaimVerification",
    "GroundingReport",
    "extract_citations",
    "split_sentences",
    "verify_rag_citations",
]

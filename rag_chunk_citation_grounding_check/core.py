"""Core sentence splitter, citation parser, and numeric/lexical entailment checker."""
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple


STOPWORDS: Set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
    "in", "is", "it", "its", "of", "on", "or", "that", "the", "to", "was", "were",
    "will", "with", "this", "these", "those", "after", "before", "into", "over",
}

NEGATION_WORDS: Set[str] = {
    "no", "not", "never", "neither", "nor", "none", "nothing", "nowhere",
    "cannot", "cant", "can't", "wont", "won't", "dont", "don't", "doesnt",
    "doesn't", "didnt", "didn't", "isnt", "isn't", "arent", "aren't", "without",
    "failed", "fails", "unable", "disabled", "prohibited",
}

CITE_RE = re.compile(r"\[(?:\^)?([A-Za-z0-9._-]+)\]")
NUMERIC_RE = re.compile(r"(?<![A-Za-z0-9_])(\$?\d+(?:[.,]\d+)?%?(?:ms|s|kb|mb|gb|x)?)(?![A-Za-z0-9_])", re.I)
SENTENCE_SPLIT_RE = re.compile(r"(?<!\d)(?<=[.!?])\s+(?=[A-Z0-9\"(\[])")


class CitationGroundingError(ValueError):
    """Raised when response text or source chunk mapping is invalid."""


@dataclass(frozen=True)
class ClaimVerification:
    """Verification verdict for a single sentence-level claim."""

    sentence_index: int
    sentence: str
    cited_chunk_ids: Tuple[str, ...]
    status: str  # "grounded", "partial", "unsupported", "contradicted", "missing_citation"
    lexical_overlap: float
    bigram_overlap: float
    missing_numbers: Tuple[str, ...]
    negation_mismatch: bool
    reason: str

    def to_dict(self) -> Dict[str, object]:
        return {
            "sentence_index": self.sentence_index,
            "sentence": self.sentence,
            "cited_chunk_ids": list(self.cited_chunk_ids),
            "status": self.status,
            "lexical_overlap": self.lexical_overlap,
            "bigram_overlap": self.bigram_overlap,
            "missing_numbers": list(self.missing_numbers),
            "negation_mismatch": self.negation_mismatch,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class GroundingReport:
    """Aggregate citation grounding report across an entire RAG response."""

    total_claims: int
    grounded_count: int
    contradicted_count: int
    unsupported_count: int
    missing_citation_count: int
    grounded_ratio: float
    overall_passed: bool
    claims: Tuple[ClaimVerification, ...]

    def to_dict(self) -> Dict[str, object]:
        return {
            "total_claims": self.total_claims,
            "grounded_count": self.grounded_count,
            "contradicted_count": self.contradicted_count,
            "unsupported_count": self.unsupported_count,
            "missing_citation_count": self.missing_citation_count,
            "grounded_ratio": self.grounded_ratio,
            "overall_passed": self.overall_passed,
            "claims": [c.to_dict() for c in self.claims],
        }


def split_sentences(text: str) -> List[str]:
    """Split a RAG answer into clean non-empty sentences."""
    cleaned = " ".join(text.strip().split())
    if not cleaned:
        return []
    parts = [p.strip() for p in SENTENCE_SPLIT_RE.split(cleaned) if p.strip()]
    return parts


def extract_citations(sentence: str) -> Tuple[str, Tuple[str, ...]]:
    """Return (sentence_without_cite_markers, ordered_unique_chunk_ids)."""
    ids: List[str] = []
    for match in CITE_RE.finditer(sentence):
        cid = match.group(1)
        if cid not in ids:
            ids.append(cid)
    stripped = CITE_RE.sub("", sentence)
    stripped = re.sub(r"\s+([.,;!?])", r"\1", stripped)
    stripped = " ".join(stripped.split()).strip()
    return stripped, tuple(ids)


def _content_tokens(text: str) -> List[str]:
    raw = re.findall(r"[a-z0-9']+|[0-9]+", text.lower())
    return [t for t in raw if t not in STOPWORDS and len(t) > 1]


def _bigrams(tokens: Sequence[str]) -> Set[str]:
    if len(tokens) < 2:
        return set()
    return {f"{tokens[i]}_{tokens[i+1]}" for i in range(len(tokens) - 1)}


def _normalize_num(tok: str) -> str:
    return tok.lower().replace(",", "")


def _extract_numbers(text: str) -> List[str]:
    return [_normalize_num(m.group(1)) for m in NUMERIC_RE.finditer(text)]


def _has_negation(text: str) -> bool:
    words = set(re.findall(r"[a-z']+", text.lower()))
    return bool(words & NEGATION_WORDS)


def verify_rag_citations(
    response_text: str,
    chunks: Dict[str, str],
    min_lexical_overlap: float = 0.45,
    require_citations: bool = True,
) -> GroundingReport:
    """Verify each sentence in a RAG answer against its cited source chunks."""
    if not isinstance(response_text, str) or not response_text.strip():
        raise CitationGroundingError("response_text must be a non-empty string")
    if not isinstance(chunks, dict) or not chunks:
        raise CitationGroundingError("chunks must be a non-empty mapping of chunk_id -> text")
    if not (0.0 <= min_lexical_overlap <= 1.0):
        raise CitationGroundingError("min_lexical_overlap must be in [0.0, 1.0]")

    sentences = split_sentences(response_text)
    if not sentences:
        raise CitationGroundingError("No verifiable sentences found in response_text")

    verifications: List[ClaimVerification] = []
    grounded_cnt = 0
    contra_cnt = 0
    unsup_cnt = 0
    missing_cite_cnt = 0

    for idx, raw_sent in enumerate(sentences, start=1):
        claim_text, cite_ids = extract_citations(raw_sent)

        if not cite_ids:
            if require_citations:
                missing_cite_cnt += 1
                verifications.append(
                    ClaimVerification(
                        sentence_index=idx,
                        sentence=raw_sent,
                        cited_chunk_ids=(),
                        status="missing_citation",
                        lexical_overlap=0.0,
                        bigram_overlap=0.0,
                        missing_numbers=(),
                        negation_mismatch=False,
                        reason="Claim lacks any [chunk_id] citation",
                    )
                )
                continue
            cite_ids = tuple(chunks.keys())

        unknown_ids = [cid for cid in cite_ids if cid not in chunks]
        if unknown_ids:
            unsup_cnt += 1
            verifications.append(
                ClaimVerification(
                    sentence_index=idx,
                    sentence=raw_sent,
                    cited_chunk_ids=cite_ids,
                    status="unsupported",
                    lexical_overlap=0.0,
                    bigram_overlap=0.0,
                    missing_numbers=(),
                    negation_mismatch=False,
                    reason=f"Cited unknown chunk IDs: {unknown_ids}",
                )
            )
            continue

        evidence_text = " ".join(chunks[cid] for cid in cite_ids)
        claim_tokens = _content_tokens(claim_text)
        ev_tokens = set(_content_tokens(evidence_text))
        claim_bi = _bigrams(claim_tokens)
        ev_bi = _bigrams(_content_tokens(evidence_text))

        lex_overlap = (
            sum(1 for t in claim_tokens if t in ev_tokens) / len(claim_tokens)
            if claim_tokens else 0.0
        )
        bi_overlap = (
            len(claim_bi & ev_bi) / len(claim_bi)
            if claim_bi else lex_overlap
        )

        ev_nums = set(_extract_numbers(evidence_text))
        ev_num_roots = {re.sub(r"[^0-9.]", "", n) for n in ev_nums}
        missing_nums = tuple(
            n for n in _extract_numbers(claim_text)
            if n not in ev_nums and re.sub(r"[^0-9.]", "", n) not in ev_num_roots
        )

        neg_mismatch = _has_negation(claim_text) != _has_negation(evidence_text) and lex_overlap >= 0.35

        if neg_mismatch:
            status = "contradicted"
            contra_cnt += 1
            reason = "Negation polarity mismatch against cited chunk(s)"
        elif missing_nums:
            status = "contradicted" if lex_overlap >= min_lexical_overlap else "unsupported"
            if status == "contradicted":
                contra_cnt += 1
            else:
                unsup_cnt += 1
            reason = f"Numeric claim(s) {list(missing_nums)} absent from cited chunk(s)"
        elif lex_overlap >= min_lexical_overlap:
            status = "grounded"
            grounded_cnt += 1
            reason = "Lexical and numeric evidence aligned with cited chunk(s)"
        elif lex_overlap >= (min_lexical_overlap * 0.55):
            status = "partial"
            unsup_cnt += 1
            reason = f"Partial lexical support ({lex_overlap:.2f} < {min_lexical_overlap:.2f})"
        else:
            status = "unsupported"
            unsup_cnt += 1
            reason = f"Insufficient lexical grounding ({lex_overlap:.2f})"

        verifications.append(
            ClaimVerification(
                sentence_index=idx,
                sentence=raw_sent,
                cited_chunk_ids=cite_ids,
                status=status,
                lexical_overlap=round(lex_overlap, 3),
                bigram_overlap=round(bi_overlap, 3),
                missing_numbers=missing_nums,
                negation_mismatch=neg_mismatch,
                reason=reason,
            )
        )

    total = len(verifications)
    ratio = round(grounded_cnt / total, 4) if total else 0.0
    passed = (contra_cnt == 0 and unsup_cnt == 0 and missing_cite_cnt == 0)
    return GroundingReport(
        total_claims=total,
        grounded_count=grounded_cnt,
        contradicted_count=contra_cnt,
        unsupported_count=unsup_cnt,
        missing_citation_count=missing_cite_cnt,
        grounded_ratio=ratio,
        overall_passed=passed,
        claims=tuple(verifications),
    )

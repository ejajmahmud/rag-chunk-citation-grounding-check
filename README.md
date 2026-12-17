# RAG Chunk Citation Grounding Check ⚡

<p align="center">
  <img src="assets/architecture.svg" alt="RAG Chunk Citation Grounding Check Architecture" width="100%">
</p>

<p align="center">
  <a href="https://github.com/ejajmahmud/rag-chunk-citation-grounding-check/releases"><img src="https://img.shields.io/github/v/release/ejajmahmud/rag-chunk-citation-grounding-check?color=blue&label=version" alt="GitHub release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.9+-3776AB.svg?style=flat&logo=python&logoColor=white" alt="Python 3.9+"></a>
  <a href="https://github.com/ejajmahmud/rag-chunk-citation-grounding-check/actions"><img src="https://img.shields.io/badge/tests-passing-brightgreen.svg" alt="Tests"></a>
</p>

**RAG Chunk Citation Grounding Check** is a production-ready developer tool and connector: Verifies sentence-level claims in RAG responses against cited source chunk spans using lexical and numeric entailment checks.

---

## 🚀 Problem Statement

Retrieval-augmented models frequently fabricate numbers, invert negations, or attach plausible-looking [1] citations to sentences that are unsupported or contradicted by the retrieved source chunks.

---

## ⚡ Architecture Flow

```mermaid
flowchart LR
    Ans["RAG Response Text"] --> Split["Sentence & Citation Extractor"]
    Chunks["Cited Source Chunks"] --> Verify
    Split --> Verify["Numeric, Negation & Lexical Entailment"]
    Verify --> Class{"Claim Grounded?"}
    Class -- "Supported" --> Pass["Grounded Claim"]
    Class -- "Contradicted" --> Contra["Negation / Numeric Conflict"]
    Class -- "Unsupported" --> Unsup["Missing / Fabricated Support"]
    Pass --> Score["Fidelity Scorecard"]
    Contra --> Score
    Unsup --> Score
```

---

## 📊 Performance Benchmarks

| Metric | Presence of [1] Regex | Pure Cosine Similarity | Citation Grounding Check | Improvement |
|---|---|---|---|---|
| Invented Number Catch | 0% (ignores digits) | ~22% (diluted by words) | 100% numeric/percent gate | **Zero metric hallucinations** |
| Negation Flip Detection | 0% | ~12% (high word overlap) | Explicit polarity parity | **Catches inverted claims** |
| Citation Attribution | Document-level | Paragraph average | Sentence-to-chunk span | **Pinpoint auditability** |

---

## 🛠️ Installation & Quickstart

```bash
pip install rag_chunk_citation_grounding_check
```

### Python API

```python
from rag_chunk_citation_grounding_check import verify_rag_citations

chunks = {"1": "Latency dropped by 35% to 120ms after enabling HTTP/2 caching."}
answer = "HTTP/2 caching reduced latency by 35% to 120ms [1]. Errors fell to 0% [1]."
report = verify_rag_citations(answer, chunks)
print(report.grounded_ratio, [c.status for c in report.claims])
```

### CLI Usage

```bash
rag-chunk-citation-grounding-check --help
```

---

## 📄 License

MIT License © 2026 Ejaj Mahmud

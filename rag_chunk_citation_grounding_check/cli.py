"""CLI entrypoint for rag-chunk-citation-grounding-check."""
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from .core import CitationGroundingError, verify_rag_citations


def _demo_payload() -> Dict[str, Any]:
    return {
        "chunks": {
            "c1": "The migration reduced p99 query latency by 42% down to 85ms using composite B-tree indexes.",
            "c2": "Authentication tokens expire after 15 minutes and do not auto-refresh on background tabs.",
        },
        "response_text": (
            "Composite B-tree indexes reduced p99 query latency by 42% to 85ms [c1]. "
            "Authentication tokens auto-refresh on background tabs after 15 minutes [c2]."
        ),
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="rag-chunk-citation-grounding-check",
        description="Verify sentence-level RAG claims against cited chunk spans.",
    )
    parser.add_argument("--demo", action="store_true", help="Run built-in RAG citation grounding demo")
    parser.add_argument("--input", type=str, help="Path to JSON file with response_text and chunks dict")
    parser.add_argument("--min-overlap", type=float, default=0.45, help="Minimum lexical overlap threshold")
    args = parser.parse_args(argv)

    try:
        if args.demo:
            data = _demo_payload()
        elif args.input:
            data = json.loads(Path(args.input).read_text(encoding="utf-8"))
        else:
            parser.error("Provide --input <rag.json> or --demo")
            return 2
        report = verify_rag_citations(
            response_text=str(data["response_text"]),
            chunks={str(k): str(v) for k, v in data["chunks"].items()},
            min_lexical_overlap=args.min_overlap,
        )
    except (OSError, KeyError, TypeError, ValueError, CitationGroundingError) as exc:
        print(json.dumps({"error": str(exc)}, indent=2), file=sys.stderr)
        return 1

    print(json.dumps(report.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

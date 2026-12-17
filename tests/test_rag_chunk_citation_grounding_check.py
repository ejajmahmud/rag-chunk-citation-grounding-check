"""Unit tests for rag-chunk-citation-grounding-check."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from rag_chunk_citation_grounding_check import (
    CitationGroundingError,
    extract_citations,
    split_sentences,
    verify_rag_citations,
)
from rag_chunk_citation_grounding_check.cli import main as cli_main


class TestRagChunkCitationGroundingCheck(unittest.TestCase):
    def test_grounded_claims_pass(self) -> None:
        chunks = {"1": "Redis cache hit rate reached 94.5% with a 60s TTL."}
        resp = "Redis cache hit rate reached 94.5% under a 60s TTL [1]."
        rep = verify_rag_citations(resp, chunks)
        self.assertTrue(rep.overall_passed)
        self.assertEqual(rep.grounded_count, 1)
        self.assertEqual(rep.claims[0].status, "grounded")

    def test_invented_number_caught_as_contradicted(self) -> None:
        chunks = {"1": "The batch worker retries failed jobs 3 times."}
        resp = "The batch worker retries failed jobs 9 times [1]."
        rep = verify_rag_citations(resp, chunks)
        self.assertFalse(rep.overall_passed)
        self.assertEqual(rep.claims[0].status, "contradicted")
        self.assertIn("9", rep.claims[0].missing_numbers)

    def test_negation_flip_caught(self) -> None:
        chunks = {"c1": "Sessions do not persist across container restarts."}
        resp = "Sessions persist across container restarts [c1]."
        rep = verify_rag_citations(resp, chunks)
        self.assertEqual(rep.claims[0].status, "contradicted")
        self.assertTrue(rep.claims[0].negation_mismatch)

    def test_missing_citation_and_unknown_chunk_id(self) -> None:
        chunks = {"1": "Python 3.12 added type parameter syntax."}
        resp = "Python 3.12 added type parameter syntax. Another claim [99]."
        rep = verify_rag_citations(resp, chunks)
        self.assertEqual(rep.missing_citation_count, 1)
        self.assertEqual(rep.unsupported_count, 1)

    def test_sentence_split_and_extract_citations(self) -> None:
        sents = split_sentences("Latency was 12.5ms [1]. Throughput hit 400 rps [^2].")
        self.assertEqual(len(sents), 2)
        clean, ids = extract_citations(sents[1])
        self.assertEqual(ids, ("2",))
        self.assertNotIn("[^2]", clean)

    def test_invalid_inputs_raise_error(self) -> None:
        with self.assertRaises(CitationGroundingError):
            verify_rag_citations("", {"1": "abc"})
        with self.assertRaises(CitationGroundingError):
            verify_rag_citations("Claim [1].", {})

    def test_cli_demo_and_input(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["--demo"])
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertEqual(out["total_claims"], 2)
        self.assertEqual(out["grounded_count"], 1)
        self.assertEqual(out["contradicted_count"], 1)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "rag.json"
            p.write_text(json.dumps({"chunks": {"1": "API rate limit is 100 rpm."}, "response_text": "API rate limit is 100 rpm [1]."}), encoding="utf-8")
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = cli_main(["--input", str(p)])
            self.assertEqual(rc2, 0)
            self.assertTrue(json.loads(buf2.getvalue())["overall_passed"])

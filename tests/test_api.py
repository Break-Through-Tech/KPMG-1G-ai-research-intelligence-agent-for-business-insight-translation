"""API tests. No API key, model or database needed. Skipped if the web packages are not installed."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

try:
    import api
except ImportError:  # fastapi or python-multipart missing
    api = None


@unittest.skipIf(api is None, "web packages not installed")
class ChatTest(unittest.TestCase):
    def test_off_topic_question_stops_at_the_relevance_floor(self):
        hit = SimpleNamespace(arxiv_id="2608.20318v1", title="A paper", page_start=1, page_end=2,
                              text="Some chunk text.", similarity=0.1, score=0.1)
        retriever = SimpleNamespace(relevance_floor=0.38, search=lambda q, k, max_per_paper=None: [hit])
        llm = mock.Mock()
        with mock.patch.object(api, "_pipeline", return_value=(retriever, llm)):
            reply = api.chat(api.ChatRequest(question="How do I bake bread?"))
        llm.invoke.assert_not_called()
        self.assertTrue(reply["abstained"])

    def test_numbered_citations_are_mapped_to_their_passages(self):
        hits = [SimpleNamespace(arxiv_id=i, title="A paper", page_start=1, page_end=2,
                                text="Some chunk text.", similarity=0.9, score=0.9)
                for i in ("2611.21577v1", "2611.21577v1", "2608.20318v1")]
        retriever = SimpleNamespace(relevance_floor=0.38, search=lambda q, k, max_per_paper=None: hits)
        llm = mock.Mock()
        llm.invoke.return_value = SimpleNamespace(text="One. [1][2] Two [3].")
        with mock.patch.object(api, "_pipeline", return_value=(retriever, llm)):
            reply = api.chat(api.ChatRequest(question="q"))
        self.assertEqual(reply["answer"], "One. [arXiv:2611.21577v1] Two [arXiv:2608.20318v1].")
        self.assertTrue(all(s["cited"] for s in reply["sources"]))


@unittest.skipIf(api is None, "web packages not installed")
class NormalizeCitationsTest(unittest.TestCase):
    hits = [SimpleNamespace(arxiv_id="2611.21577v1"), SimpleNamespace(arxiv_id="2608.20318v1")]

    def test_lists_are_split_and_versions_filled_in(self):
        both = "[arXiv:2611.21577v1][arXiv:2608.20318v1]"
        self.assertEqual(api.normalize_citations("A [1, 2].", self.hits), f"A {both}.")
        self.assertEqual(api.normalize_citations("A [arXiv:2611.21577, arXiv:2608.20318].", self.hits), f"A {both}.")

    def test_lenticular_citations_are_mapped_like_the_others(self):
        text = "A provider【1†L3-L7】【2†L1-L5】. B【arXiv:2608.20318】. C 【2】."
        one, two = "[arXiv:2611.21577v1]", "[arXiv:2608.20318v1]"
        self.assertEqual(api.normalize_citations(text, self.hits), f"A provider{one}{two}. B{two}. C {two}.")
        self.assertEqual(api.normalize_citations("D【9†L1】 and 【注】.", self.hits), "D【9†L1】 and 【注】.")

    def test_other_brackets_are_left_alone(self):
        text = "Prior work [14], a range [0, 1], an upload [arXiv:my-notes], a word [sic]."
        self.assertEqual(api.normalize_citations(text, self.hits), text)


if __name__ == "__main__":
    unittest.main()

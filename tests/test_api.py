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


if __name__ == "__main__":
    unittest.main()

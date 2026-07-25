import unittest

from rag.chunker import Chunk
from rag.vector_store import VectorStore
from rag.chat_engine import ChatEngine


def sample():
    return [
        Chunk("leak", "Gas Leak Detection", "Safety", 0,
              "Use a calibrated combustible gas detector to find a leak near flanges and joints."),
        Chunk("valve", "Valve Maintenance", "Maintenance", 0,
              "Inject valve grease through the sealant fitting and cycle the valve open and close."),
        Chunk("ppe", "PPE Requirements", "Safety", 0,
              "A personal H2S monitor is mandatory in sour areas with escape breathing apparatus."),
    ]


class TestVectorStore(unittest.TestCase):
    def store(self):
        s = VectorStore(":memory:")
        s.add_chunks(sample())
        return s

    def test_add_and_count(self):
        s = self.store()
        self.assertEqual(s.count(), 3)
        s.close()

    def test_search_ranks_relevant_first(self):
        s = self.store()
        results = s.search("how do I detect a gas leak", 3)
        self.assertGreaterEqual(len(results), 1)
        self.assertEqual(results[0]["doc_id"], "leak")
        self.assertGreater(results[0]["score"], 0)
        s.close()

    def test_search_top_k(self):
        s = self.store()
        self.assertEqual(len(s.search("gas safety valve", 1)), 1)
        s.close()

    def test_search_unrelated_empty(self):
        s = self.store()
        self.assertEqual(s.search("photosynthesis chlorophyll biology"), [])
        s.close()

    def test_remove_document_idempotent(self):
        s = self.store()
        s.remove_document("valve")
        self.assertEqual(s.count(), 2)
        s.add_chunks([sample()[1]])
        self.assertEqual(s.count(), 3)
        s.close()

    def test_list_documents(self):
        s = self.store()
        docs = s.list_documents()
        self.assertEqual(len(docs), 3)
        self.assertTrue(all(d["chunks"] == 1 for d in docs))
        s.close()


class _FakeModel:
    ready = True
    message = "ready"

    def stream_chat(self, messages):
        yield "Detect a gas leak "
        yield "with a calibrated detector."


class _UnavailableModel:
    ready = False
    message = "not installed"

    def stream_chat(self, messages):  # pragma: no cover - never called
        raise RuntimeError("should not be called")


class TestChatEngine(unittest.TestCase):
    def test_ask_streams_sources_tokens_done(self):
        s = VectorStore(":memory:")
        s.add_chunks(sample())
        engine = ChatEngine(s, _FakeModel())
        events = list(engine.ask("How do I detect a gas leak?"))
        types = [e["type"] for e in events]
        self.assertEqual(types[0], "sources")
        self.assertIn("done", types)
        tokens = "".join(e["text"] for e in events if e["type"] == "token")
        self.assertIn("calibrated detector", tokens)
        s.close()

    def test_ask_without_model_returns_passage(self):
        s = VectorStore(":memory:")
        s.add_chunks(sample())
        engine = ChatEngine(s, _UnavailableModel())
        events = list(engine.ask("gas leak"))
        tokens = "".join(e["text"] for e in events if e["type"] == "token")
        self.assertIn("not ready", tokens)
        s.close()

    def test_ask_no_match_fallback(self):
        s = VectorStore(":memory:")
        s.add_chunks(sample())
        engine = ChatEngine(s, _FakeModel())
        events = list(engine.ask("photosynthesis chlorophyll biology"))
        tokens = "".join(e["text"] for e in events if e["type"] == "token")
        self.assertIn("not available in the local knowledge base", tokens)
        s.close()


if __name__ == "__main__":
    unittest.main()

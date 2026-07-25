import unittest

from rag.chunker import parse_front_matter, chunk_text, document_to_chunks


class TestChunker(unittest.TestCase):
    def test_parse_front_matter(self):
        raw = "---\ntitle: Leak Detection\ncategory: Safety\nid: S-1\n---\n# Body\ntext"
        meta, body = parse_front_matter(raw)
        self.assertEqual(meta["title"], "Leak Detection")
        self.assertEqual(meta["category"], "Safety")
        self.assertEqual(meta["id"], "S-1")
        self.assertTrue(body.startswith("# Body"))

    def test_no_front_matter(self):
        meta, body = parse_front_matter("# Just a title\nno meta")
        self.assertEqual(meta, {})
        self.assertTrue(body.startswith("# Just a title"))

    def test_chunk_overlap(self):
        words = " ".join(f"w{i}" for i in range(500))
        chunks = chunk_text(words, 200, 25)
        self.assertGreaterEqual(len(chunks), 3)
        first = chunks[0].split()
        second = chunks[1].split()
        self.assertEqual(second[0], first[200 - 25])

    def test_short_text_single_chunk(self):
        self.assertEqual(chunk_text("only a few words", 200, 25), ["only a few words"])

    def test_document_to_chunks_front_matter(self):
        chunks = document_to_chunks("---\ntitle: Valve Care\nid: MAINT-9\n---\nbody", "x.md")
        self.assertEqual(chunks[0].doc_id, "MAINT-9")
        self.assertEqual(chunks[0].title, "Valve Care")
        self.assertEqual(chunks[0].chunk_index, 0)

    def test_document_to_chunks_fallback(self):
        chunks = document_to_chunks("# Fallback Title\nbody", "my-doc.md")
        self.assertEqual(chunks[0].doc_id, "my-doc")
        self.assertEqual(chunks[0].title, "Fallback Title")


if __name__ == "__main__":
    unittest.main()

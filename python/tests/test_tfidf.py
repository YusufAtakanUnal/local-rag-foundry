import math
import unittest

from rag.tfidf import (
    tokenize,
    term_frequency,
    compute_idf,
    tfidf_vector,
    cosine_similarity,
    cosine_dense,
)


class TestTfidf(unittest.TestCase):
    def test_tokenize_strips_punctuation_and_stopwords(self):
        self.assertEqual(
            tokenize("The Gas leak, detected! at valve."),
            ["gas", "leak", "detected", "valve"],
        )

    def test_term_frequency_counts(self):
        tf = term_frequency("gas gas leak")
        self.assertEqual(tf["gas"], 2)
        self.assertEqual(tf["leak"], 1)

    def test_cosine_identical_and_disjoint(self):
        a = term_frequency("gas leak detection")
        self.assertAlmostEqual(cosine_similarity(a, dict(a)), 1.0, places=9)
        c = term_frequency("valve grease lubrication")
        self.assertEqual(cosine_similarity(dict(a), dict(c)), 0.0)

    def test_idf_downweights_common_terms(self):
        corpus = [
            term_frequency("gas leak"),
            term_frequency("gas valve"),
            term_frequency("gas pressure"),
        ]
        idf = compute_idf(corpus)
        self.assertLess(idf["gas"], idf["leak"])

    def test_tfidf_vector_applies_idf(self):
        idf = {"gas": 0.5, "leak": 2.0}
        vec = tfidf_vector(term_frequency("gas leak leak"), idf)
        self.assertEqual(vec["gas"], 0.5)
        self.assertEqual(vec["leak"], 4.0)

    def test_cosine_dense(self):
        self.assertAlmostEqual(cosine_dense([1, 2, 3], [1, 2, 3]), 1.0, places=9)
        self.assertEqual(cosine_dense([1, 0], [0, 1]), 0.0)
        self.assertEqual(cosine_dense([1, 2, 3], [1, 2]), 0.0)  # length mismatch
        self.assertGreater(cosine_dense([1, 1, 0], [1, 0, 0]), 0.0)


if __name__ == "__main__":
    unittest.main()

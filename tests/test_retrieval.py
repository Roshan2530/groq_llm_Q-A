import unittest

from app import chunk_text, retrieve_chunks


class RetrievalTests(unittest.TestCase):
    def test_chunk_text_splits_long_text(self):
        text = " ".join(["word"] * 300)
        chunks = chunk_text(text, chunk_size=100, overlap=20)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(chunks))

    def test_retrieval_ranks_relevant_chunk(self):
        chunks = [
            "Python is a programming language used for automation.",
            "The Claude API accepts messages and returns model responses.",
            "A garden needs sunlight and water.",
        ]
        results = retrieve_chunks("How does the Claude API return responses?", chunks)
        self.assertEqual(results[0][0], 1)

    def test_invalid_chunk_settings_raise(self):
        with self.assertRaises(ValueError):
            chunk_text("hello world", chunk_size=10, overlap=10)


if __name__ == "__main__":
    unittest.main()

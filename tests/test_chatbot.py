import io
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
from pypdf import PdfWriter

sys.path.insert(0, str(Path(__file__).parent.parent))

from answer import ask, build_message, read_answer
from pdf_reader import Passage, read_pdf, split_words
from search import Index

LEAVE = Passage("Staff get 24 days of leave", "rules.pdf", 3)
PAY = Passage("Salary is paid monthly", "rules.pdf", 7)


class WordCounter:
    """A stand-in for the real model: counts a few known words."""

    WORDS = ["leave", "salary", "days"]

    def vector(self, text):
        return np.array([float(text.lower().count(w)) for w in self.WORDS])

    def passages(self, texts):
        return np.array([self.vector(t) for t in texts])

    question = vector


def text_block(text, *indexes):
    return NS(type="text", text=text, citations=[NS(document_index=i) for i in indexes])


class SplitTests(unittest.TestCase):
    def test_pieces_overlap_and_cover_everything(self):
        words = [str(n) for n in range(10)]
        pieces = split_words(" ".join(words), size=4, overlap=1)
        self.assertEqual(pieces, ["0 1 2 3", "3 4 5 6", "6 7 8 9"])

    def test_empty_text_gives_nothing(self):
        self.assertEqual(split_words("  \n "), [])

    def test_overlap_must_be_smaller_than_size(self):
        with self.assertRaises(ValueError):
            split_words("a b", size=2, overlap=2)

    def test_page_without_text_gives_no_passages(self):
        writer, file = PdfWriter(), io.BytesIO()
        writer.add_blank_page(width=200, height=200)
        writer.write(file)
        self.assertEqual(read_pdf(io.BytesIO(file.getvalue()), "scan.pdf"), [])


class SearchTests(unittest.TestCase):
    def test_best_passage_comes_first(self):
        results = Index([PAY, LEAVE], WordCounter()).search("How many days of leave?")
        self.assertEqual(results[0][0], LEAVE)
        self.assertGreater(results[0][1], results[1][1])

    def test_top_limits_results(self):
        self.assertEqual(len(Index([PAY, LEAVE], WordCounter()).search("leave", top=1)), 1)

    def test_unknown_words_do_not_crash(self):
        results = Index([PAY], WordCounter()).search("zebra")
        self.assertEqual(results[0][1], 0.0)

    def test_empty_index_is_refused(self):
        with self.assertRaises(ValueError):
            Index([], WordCounter())


class AnswerTests(unittest.TestCase):
    def test_each_passage_is_a_document_with_its_page(self):
        content = build_message("How much leave?", [LEAVE, PAY])[0]["content"]
        self.assertEqual(content[0]["title"], "rules.pdf, page 3")
        self.assertTrue(all(d["citations"]["enabled"] for d in content[:2]))
        self.assertEqual(content[2]["text"], "How much leave?")

    def test_markers_match_the_cited_sources(self):
        response = NS(stop_reason="end_turn", content=[
            NS(type="thinking", thinking=""),
            text_block("Paid monthly.", 1, 1), text_block(" 24 days.", 0),
        ])
        answer = read_answer(response, [LEAVE, PAY])
        self.assertEqual(answer.text, "Paid monthly. [1] 24 days. [2]")
        self.assertEqual(answer.sources, [PAY, LEAVE])

    def test_refusal_is_explained(self):
        answer = read_answer(NS(stop_reason="refusal", content=[]), [LEAVE])
        self.assertIn("declined", answer.text)

    def test_ask_sends_only_the_given_passages(self):
        sent = {}

        def create(**kwargs):
            sent.update(kwargs)
            return NS(stop_reason="end_turn", content=[NS(type="text", text="Hi", citations=None)])

        client = NS(beta=NS(messages=NS(create=create)))
        self.assertEqual(ask("Q?", [PAY], client).text, "Hi")
        self.assertEqual(len(sent["messages"][0]["content"]), 2)


if __name__ == "__main__":
    unittest.main()

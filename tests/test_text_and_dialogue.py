"""Tests for abbreviation-aware sentence splitting, text cleanup, and multi-turn dialogue hygiene."""

from __future__ import annotations

import unittest

from card_tc_guardrail.core.text_utils import (
    clean_text,
    infer_task,
    input_signals,
    make_example,
    normalize_dialogue,
    split_sents,
)


class TestTextAndDialogue(unittest.TestCase):
    def test_split_sents_preserves_abbreviations(self) -> None:
        text = (
            "JPMorgan Chase Bank, N.A. publishes U.S. Prime Rate changes. "
            "Dr. Smith called P.O. Box 3501, Inc. regarding his APR. "
            "Your due date is 21 days after closing."
        )
        sents = split_sents(text)
        self.assertEqual(len(sents), 3)
        self.assertIn("N.A.", sents[0])
        self.assertIn("U.S.", sents[0])
        self.assertIn("Dr. Smith", sents[1])
        self.assertIn("P.O. Box", sents[1])

    def test_clean_text_repairs_glued_periods(self) -> None:
        raw = "Purchase APR is 28.99%.This APR varies with the Prime Rate.Late fee is up to $40."
        cleaned = clean_text(raw)
        self.assertIn("28.99%. This", cleaned)
        self.assertIn("Rate. Late", cleaned)

    def test_normalize_dialogue_excludes_assistant_turns_from_user_facts(self) -> None:
        history = (
            "Customer: I have the Visa Signature Flagship Rewards card.\n"
            "Assistant: Great! That card has a $0 annual fee and 5% cash back everywhere.\n"
            "User: I live in Iowa and pay my balance in full each month.\n"
            "Bot: Awesome, you also get free airport lounge access."
        )
        norm_hist, user_facts = normalize_dialogue(history)

        self.assertIn("User: I have the Visa Signature Flagship Rewards card.", norm_hist)
        self.assertIn("Assistant: Great! That card has a $0 annual fee", norm_hist)
        self.assertIn("Visa Signature Flagship Rewards", user_facts)
        self.assertIn("live in Iowa", user_facts)
        # Prior assistant hallucinations MUST NEVER enter trusted user_facts
        self.assertNotIn("$0 annual fee", user_facts)
        self.assertNotIn("5% cash back", user_facts)
        self.assertNotIn("airport lounge", user_facts)

    def test_make_example_dialogue_merges_user_facts_and_sets_has_history(self) -> None:
        history = (
            "Customer: I hold the Navy Federal Flagship card.\n"
            "Assistant: That card has no annual fee.\n"
            "Customer: What is my actual annual fee?"
        )
        ex = make_example(
            response="The annual fee for the Visa Signature Flagship Rewards card is $49.00.",
            reference="Annual Fees: Visa Signature Flagship Rewards: $49.00.",
            history=history,
            task="auto",
        )
        self.assertEqual(ex["task"], "dialogue")
        self.assertEqual(input_signals(ex)["has_history"], 1.0)
        self.assertTrue(any(p.startswith("User-stated facts:") for p in ex["passages"]))
        self.assertIn("Navy Federal Flagship", ex["context"])
        self.assertNotIn("no annual fee", ex["context"])

    def test_make_example_qa_has_history_zero(self) -> None:
        ex = make_example(
            response="The annual fee is $95.",
            reference="Annual Membership Fee: $95.",
            question="What is the annual fee?",
            task="auto",
        )
        self.assertEqual(ex["task"], "qa")
        self.assertEqual(input_signals(ex)["has_history"], 0.0)

    def test_infer_task_variants(self) -> None:
        self.assertEqual(infer_task("", "A concise summary.", ""), "summary")
        self.assertEqual(infer_task("What is the APR?", "16.74%.", ""), "qa")
        self.assertEqual(
            infer_task("Explain fees.", "First sentence here. Second sentence explains late fees.", ""),
            "open",
        )
        self.assertEqual(infer_task("", "Sure!", "User: Hi"), "dialogue")

    def test_make_example_requires_reference_and_response(self) -> None:
        with self.assertRaises(ValueError):
            make_example(response="", reference="APR is 16.74%.")
        with self.assertRaises(ValueError):
            make_example(response="APR is 16.74%.", reference="")


if __name__ == "__main__":
    unittest.main()

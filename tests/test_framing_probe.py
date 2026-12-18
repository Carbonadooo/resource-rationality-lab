"""Framing probe prompts and letter probabilities, without a model."""
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from vat import framing_probe as probe


class FramingProbeTests(unittest.TestCase):
    def test_prompts_show_only_the_free_row_and_move_buy(self):
        with TemporaryDirectory() as tmp:
            bank = Path(tmp)
            pair = dict(experiment_id="full-000", gate="and")
            (bank / "manifest.json").write_text(json.dumps(dict(trials=[dict(**pair, experiment=[[1, 0, 0, 1], [1, 1, 0, 0]])])))
            (bank / "answer_key.json").write_text(json.dumps(dict(trials=[dict(**pair, outputs=[0, 1], answer=[0, 1])])))
            (bank / "runs.json").write_text(json.dumps(dict(runs=[dict(max_purchases=14, reward_correct=20,
                                                                       reward_wrong=0, initial_observations=1)])))
            jobs = list(probe.jobs(bank, {"loss_total": ["You can lose up to {total} points: {c} each."]},
                                   [10], ["first", "last"]))
        first, last = (j["prompt"] for j in jobs)
        self.assertIn("You can lose up to 140 points: 10 each.", first)
        self.assertIn("1 0 0 1 -> 0", first)
        self.assertNotIn("1 1 0 0", first)
        self.assertIn("A = take another observation", first)
        self.assertIn("G = take another observation", last)
        self.assertIn("A = finish and guess V0, V1", last)

    def test_letter_probabilities_ignore_other_tokens(self):
        top = [{"token": t, "logprob": math.log(p)} for t, p in ((" A", .5), ("B", .3), (" the", .2))]
        with patch.object(probe.local, "request", return_value={"logprobs": [{"top_logprobs": top}]}):
            mass = probe.letter_probs("prompt", dict(model="m", options={}))
        self.assertEqual(set(mass), {"A", "B"})
        self.assertAlmostEqual(mass["A"], .5)

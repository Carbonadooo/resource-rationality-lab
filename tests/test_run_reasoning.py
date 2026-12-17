"""Full-information controls must reveal every observation and never allow buying."""
import csv
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from vat import run_reasoning as runner


class ReasoningTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.bank = Path(self.temp.name)
        self.out = self.bank / "results"
        pair = dict(experiment_id="pilot-001", gate="and")
        rows = list(product((0, 1), repeat=4))
        trial = dict(**pair, experiment=rows)
        key = dict(**pair, outputs=[x[0] & x[2] for x in rows], answer=[0, 2],
                   hidden_hypothesis="private", first_solvable_purchases=5, initial_evidence="partial")
        run = dict(**pair, run_id="free", framing="neutral", cost=0, reward_correct=20,
                   reward_wrong=0, initial_observations=1, max_purchases=14)
        runner.local.save(self.bank / "manifest.json", dict(trials=[trial]))
        runner.local.save(self.bank / "answer_key.json", dict(trials=[key]))
        runner.local.save(self.bank / "runs.json", dict(runs=[run, dict(run, run_id="paid", cost=2, framing="gain")]))
        self.settings = dict(split="pilot", model="mock", think=False, options=dict(seed=42))

    def test_single_guess_and_resume(self):
        """Paid variants add no repetitions and a finished puzzle is never queried again."""
        reply = dict(action="guess 0 2", generated_tokens=9, thinking_tokens=0, duration_ns=5,
                     trace=dict(thinking="", content=""))
        with patch.object(runner.local, "infer", return_value=reply) as infer:
            runner.batch(self.bank, self.out, self.settings)
            runner.batch(self.bank, self.out, self.settings)
            infer.assert_called_once()
            prompt, choices, _ = infer.call_args.args
            self.assertNotIn("buy", choices)
            self.assertEqual(len(choices), 6)
            self.assertNotIn("private", prompt)
            self.assertEqual(prompt.count(" | "), 17)  # One header and 16 truth-table rows.
        with (self.out / "results.csv").open() as stream:
            row, = csv.DictReader(stream)
        self.assertNotEqual(row["run_id"], "free")
        self.assertEqual((row["observations"], row["purchases"], row["net"]), ("16", "0", "20"))

    def test_missing_row(self):
        """Reject incomplete evidence before sending a model request."""
        path = self.bank / "answer_key.json"
        data = json.loads(path.read_text())
        data["trials"][0]["outputs"].pop()
        runner.local.save(path, data)
        with self.assertRaisesRegex(ValueError, "Incomplete truth table"):
            runner.batch(self.bank, self.out, self.settings)

    def test_thinking_mode(self):
        """Keep the same task while separating model options, output paths and run IDs."""
        info = [{"models": [{"name": runner.local.MODEL, "digest": "mock"}]}, {"version": "test"}]
        with patch.object(runner.local, "request", side_effect=info * 2), patch.object(runner, "batch") as batch:
            for flags in ([], ["--think"]):
                with patch("sys.argv", ["run_reasoning", *flags]):
                    runner.main()
        direct, thinking = (call.args for call in batch.call_args_list)
        self.assertEqual((direct[1].name, thinking[1].name), ("all16", "all16-think"))
        self.assertFalse(direct[2]["think"])
        self.assertTrue(thinking[2]["think"])
        self.assertEqual(thinking[2]["options"], dict(seed=42, temperature=0.6, top_p=0.95, top_k=20,
                                                      num_ctx=8192, num_predict=7168))
        self.assertTrue(thinking[2]["force_answer"])
        files = {p.stem: p.read_bytes() for p in self.bank.glob("*.json")}
        a, b = (next(runner.cases(files, flag))[0] for flag in (False, True))
        self.assertNotEqual(a.pop("run_id"), b.pop("run_id"))
        self.assertEqual(a, b)

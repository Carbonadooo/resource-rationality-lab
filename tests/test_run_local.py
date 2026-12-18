"""Offline checks for the unattended runner. No GPU or Ollama required."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from vat import run_local as runner


class LocalRunTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.bank = Path(self.temp.name)
        self.out = self.bank / "out"
        self.settings = dict(model="test", split="pilot", think=False, options=dict(seed=42))
        pair = dict(experiment_id="pilot-001", gate="and")
        self.trial = dict(**pair, experiment=[[1, 0, 0, 0], [1, 1, 0, 0], [0, 1, 1, 1]])
        self.key = dict(**pair, outputs=[0, 1, 0], answer=[0, 1],
                        first_solvable_purchases=1, initial_evidence="partial")
        self.run = dict(**pair, run_id="one", initial_observations=1, max_purchases=1,
                        cost=2, reward_correct=20, reward_wrong=0, framing="loss",
                        payoff_text="Pay two points.")
        runner.save(self.bank / "manifest.json", dict(trials=[self.trial]))
        runner.save(self.bank / "answer_key.json", dict(trials=[self.key]))
        runner.save(self.bank / "runs.json", dict(runs=[self.run]))

    def step(self, action):
        return dict(action=action, generated_tokens=5, thinking_tokens=0, duration_ns=10,
                    trace=dict(thinking="", content=json.dumps(dict(action=action))))

    def rows(self):
        with (self.out / "results.csv").open() as stream:
            return list(csv.DictReader(stream))

    def test_resume_and_prefix_privacy(self):
        """A restart reuses a paid observation without charging or calling twice."""
        with patch.object(runner, "infer", side_effect=[self.step("buy"), KeyboardInterrupt]) as call:
            with self.assertRaises(KeyboardInterrupt):
                runner.batch(self.bank, self.out, self.settings)
            prompt, choices, _ = call.call_args_list[0].args
            self.assertIn("1 0 0 0 | 0", prompt)
            self.assertNotIn("1 1 0 0 | 1", prompt)
            self.assertNotIn("first_solvable", prompt)
            self.assertIn("buy", choices)
        with patch.object(runner, "infer", return_value=self.step("guess 0 1")) as call:
            runner.batch(self.bank, self.out, self.settings)
            runner.batch(self.bank, self.out, self.settings)
            call.assert_called_once()
            prompt, choices, _ = call.call_args.args
            self.assertNotIn("buy", choices)
            self.assertIn("1 1 0 0 | 1", prompt)
            self.assertNotIn("0 1 1 1 | 0", prompt)
        row, = self.rows()
        self.assertEqual((row["purchases"], row["net"], row["score"]), ("1", "18", "20"))
        with self.assertRaisesRegex(ValueError, "settings changed"):
            runner.batch(self.bank, self.out, dict(self.settings, think=True))

    def test_and_or_choices_and_wrong_guess(self):
        """A wrong immediate answer earns only the unspent allocation."""
        _, choices = runner.decision(dict(self.run, gate="and_or"), [([1, 0, 0, 0], 0)])
        self.assertEqual(len(choices), 5)
        self.assertIn("guess 0 2 3", choices)
        with patch.object(runner, "infer", return_value=self.step("guess 2 3")):
            runner.batch(self.bank, self.out, self.settings)
        row, = self.rows()
        self.assertEqual((row["correct"], row["net"], row["score"]), ("False", "0", "2"))

    def test_invalid_reply_and_retry(self):
        """A failed run remains pending while subsequent conditions finish."""
        runner.save(self.bank / "runs.json", dict(runs=[self.run, dict(self.run, run_id="two")]))
        with patch.object(runner, "infer", side_effect=[ValueError("length"), self.step("guess 0 1")]):
            with self.assertRaises(SystemExit):
                runner.batch(self.bank, self.out, self.settings)
        self.assertEqual([r["run_id"] for r in self.rows()], ["two"])
        with patch.object(runner, "infer", return_value=self.step("guess 0 2")) as call:
            runner.batch(self.bank, self.out, self.settings)
            call.assert_called_once()
        self.assertEqual({r["run_id"] for r in self.rows()}, {"one", "two"})

    def test_sentence_encoding(self):
        """Sentences show the same prefix, score named guesses and keep separate run IDs."""
        settings = dict(self.settings, encoding="sentences")
        with patch.object(runner, "infer", side_effect=[self.step("buy"), self.step("guess one two")]) as call:
            runner.batch(self.bank, self.out, settings)
        first, choices, _ = call.call_args_list[0].args
        self.assertIn("Switch one is activated, switches two, three and four are not, "
                      "and the activator is off.", first)
        self.assertNotIn("|", first)
        self.assertIn("guess one two", choices)
        second = call.call_args_list[1].args[0]
        self.assertIn("Switches one and two are activated, switches three and four are not, "
                      "and the activator is on.", second)
        self.assertNotIn("activator is off.\nSwitches two, three", second)  # Third row stays hidden.
        row, = self.rows()
        self.assertEqual((row["guess"], row["correct"], row["encoding"]), ("[0, 1]", "True", "sentences"))
        self.assertNotEqual(row["run_id"], "one")
        self.assertEqual(runner.sentence((0, 0, 0, 0), 0), "No switches are activated, and the activator is off.")
        self.assertEqual(runner.sentence((1, 1, 1, 1), 1), "All switches are activated, and the activator is on.")

    def test_budget_forcing(self):
        """Exhausted reasoning is closed and answered once; the trace keeps both requests."""
        settings = dict(self.settings, think=True, force_answer=True, options=dict(num_predict=8))
        long = dict(done_reason="length", eval_count=8, total_duration=5,
                    message=dict(thinking="Row one rules out", content=""))
        answer = dict(done_reason="stop", eval_count=3, total_duration=2,
                      message=dict(content='guess 0 1"}'))
        with patch.object(runner, "request", side_effect=[long, answer]) as call:
            step = runner.infer("prompt", ["buy", "guess 0 1"], settings)
        follow_up = call.call_args_list[1].args[1]
        self.assertNotIn("format", follow_up)
        self.assertEqual(follow_up["messages"][-1]["content"], runner.FORCE_PREFIX)
        self.assertEqual(follow_up["messages"][-1]["role"], "assistant")
        self.assertTrue(follow_up["messages"][-1]["thinking"].startswith("Row one rules out"))
        self.assertEqual((step["action"], step["forced"], step["generated_tokens"], step["duration_ns"]),
                         ("guess 0 1", True, 11, 7))
        self.assertEqual(step["trace"]["thinking"], "Row one rules out")
        bare = dict(done_reason="stop", eval_count=2, total_duration=1, message=dict(content='guess"}'))
        rest = dict(done_reason="stop", eval_count=4, total_duration=1, message=dict(content='0 1"}'))
        with patch.object(runner, "request", side_effect=[long, bare, rest]) as call:
            step = runner.infer("prompt", ["buy", "guess 0 1"], settings)
        self.assertEqual(call.call_args_list[2].args[1]["messages"][-1]["content"], runner.FORCE_PREFIX + "guess ")
        self.assertEqual((step["action"], step["generated_tokens"]), ("guess 0 1", 14))
        shuffled = dict(done_reason="stop", eval_count=4, total_duration=1, message=dict(content='guess 3 1 2"}'))
        with patch.object(runner, "request", side_effect=[long, shuffled]):
            step = runner.infer("prompt", ["buy", "guess 0 1 2", "guess 1 2 3"], settings)
        self.assertEqual(step["action"], "guess 1 2 3")
        with patch.object(runner, "request", return_value=long), self.assertRaises(ValueError):
            runner.infer("prompt", ["guess 0 1"], dict(settings, force_answer=False))

    def test_reject_truncated_or_illegal_action(self):
        """A capped run cannot buy, even if the provider violates its schema."""
        for reason in ("length", "stop"):
            reply = dict(done_reason=reason, message=dict(content=json.dumps(dict(action="buy"))))
            with patch.object(runner, "request", return_value=reply), self.assertRaises(ValueError):
                runner.infer("prompt", ["guess 0 1"], self.settings)

    def test_reasoning_trace(self):
        """Split reasoning from answer tokens and keep truncated attempts without scoring them."""
        tokens = [("Hm", -0.5), (" ok", 0.0), ('{"action": "guess 0 1"}', -0.1)]
        reply = dict(done_reason="stop", eval_count=5, total_duration=10, created_at="t",
                     message=dict(thinking="Hm ok", content='{"action": "guess 0 1"}'),
                     logprobs=[dict(token=t, logprob=p, bytes=list(t.encode()),
                                    top_logprobs=[dict(token=t, logprob=p)]) for t, p in tokens])
        truncated = dict(done_reason="length", eval_count=2, total_duration=4,
                         message=dict(thinking="Hm ok", content=""), logprobs=reply["logprobs"][:2])
        with patch.object(runner, "request", side_effect=[truncated, reply]):
            with self.assertRaises(SystemExit):
                runner.batch(self.bank, self.out, self.settings)
            self.assertFalse((self.out / "results.csv").exists())
            runner.batch(self.bank, self.out, self.settings)
        row, = self.rows()
        self.assertEqual(row["thinking_tokens"], "2")
        log = json.loads((self.out / "reasoning" / "one.json").read_text())
        self.assertEqual([a["status"] for a in log["attempts"]],
                         ["Incomplete generation: length", "scored"])
        scored = log["attempts"][1]
        self.assertEqual((scored["thinking"], scored["logprobs"]), ("Hm ok", [-0.5, 0.0, -0.1]))
        self.assertEqual(scored["top_logprobs"][0], [["Hm", -0.5]])
        decision, = json.loads((self.out / "runs" / "one.json").read_text())["decisions"]
        self.assertEqual(decision["attempt"], 1)
        self.assertNotIn("first_solvable", json.dumps(log))

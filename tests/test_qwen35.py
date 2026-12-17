"""Offline end-to-end checks for the free-generation runner."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from contextlib import contextmanager

from vat import dataset, qwen35 as q, run_local as local, run_qwen35 as runner
from vat import setup_qwen35 as setup


def answer(content, finish="stop"):
    return dict(choices=[dict(finish_reason=finish, message=dict(content=content))],
                usage=dict(prompt_tokens=234, completion_tokens=77))


class FreeGeneration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank = dataset.generate_set(dataset.Config(), "pilot", 8675309, 1)
        cls.files = {k: json.dumps(cls.bank[k]).encode() for k in ("manifest", "runs", "answer_key")}

    def test_no_constraints_or_budget_forcing(self):
        body = q.payload("only this prompt", dict(options=q.options()))
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(body["messages"], [{"role": "user", "content": "only this prompt"}])
        self.assertEqual(body["max_tokens"], 16384)
        self.assertEqual(q.options()["num_ctx"], 18432)
        self.assertFalse(set(body) & {"format", "grammar", "response_format", "stop", "num_ctx"})
        self.assertEqual((body["temperature"], body["top_p"], body["top_k"]), (1.0, 0.95, 20))
        with self.assertRaises(ValueError):
            q.options(0)

    def test_only_final_action(self):
        content = 'Example {"action":"buy"} should not be taken.\n{"action":"guess 0 2"}'
        step = q.interpret(answer(content), ["buy", "guess 0 2"], 3)
        self.assertEqual(step["action"], "guess 0 2")
        self.assertEqual(step["trace"]["content"], content)
        self.assertEqual(step["trace"]["explanation"], content.splitlines()[0])
        self.assertFalse(step["forced"])
        fenced = 'Reason\n```json\n{"action":"guess one three"}\n```'
        self.assertEqual(q.parse_final(fenced, ["guess one three"]), ("guess one three", "Reason"))
        multi = '{\n"action": "guess 0 2 3"\n}'
        for ending in (multi, "```json\n" + multi + "\n```"):
            self.assertEqual(q.parse_final("Reason\n" + ending, ["guess 0 2 3"]),
                             ("guess 0 2 3", "Reason"))
        with self.assertRaises(ValueError):
            q.parse_final("Reason\n```json\n" + multi + "\n" + multi + "\n```", ["guess 0 2 3"])

    def test_never_score_malformed_capped_or_truncated(self):
        for text in ('A', '', '{"action":"buy"}', '{"action":"guess 0 2"}\nOther text',
                     '{"action":"guess 2 0"}', '{"action":"guess 0 2","another":0}',
                     '{"action":"buy","action":"guess 0 2"}', '["guess 0 2"]'):
            with self.subTest(text=text), self.assertRaises(local.Incomplete):
                q.interpret(answer(text), ["guess 0 2"], 3)
        with self.assertRaises(local.Incomplete):
            q.interpret(answer('{"action":"buy"}', "length"), ["buy"], 0)
        other = answer("")
        other["choices"][0]["message"]["reasoning_content"] = '{"action":"buy"}'
        with self.assertRaises(local.Incomplete):
            q.interpret(other, ["buy"], 0)

    def test_question_views(self):
        sequential = runner.cases(self.files, "sequential")
        self.assertEqual(len(sequential), 10)
        first = runner.opening(sequential[0], "digits")
        self.assertEqual(first["prompt"].count(" | "), 2)
        self.assertNotIn("outputs", first)
        self.assertNotIn("first_solvable", json.dumps(first))
        self.assertIn("buy", first["choices"])
        full = runner.cases(self.files, "all16")
        self.assertEqual(len(full), 2)
        for case in full:
            item = runner.opening(case, "digits")
            self.assertNotIn("buy", item["choices"])
            self.assertEqual(item["prompt"].count(" | "), 17)
        resolved = runner.cases(self.files, "resolved9")
        self.assertGreater(len(resolved), 0)
        for case in resolved:
            item = runner.opening(case, "digits")
            self.assertNotIn("buy", item["choices"])
            self.assertEqual(item["prompt"].count(" | "), 10)
            self.assertLessEqual(case[2]["first_solvable_purchases"], 8)
        bad = json.loads(self.files["answer_key"])
        bad["trials"][0]["answer"] = []
        with self.assertRaisesRegex(ValueError, "scoring key"):
            runner.cases(dict(self.files, answer_key=json.dumps(bad)), "sequential")

    def test_selection_export_and_resume(self):
        with TemporaryDirectory() as tmp:
            bank = Path(tmp) / "pilot"
            bank.mkdir()
            out = Path(tmp) / "results"
            for name, data in self.files.items():
                (bank / (name + ".json")).write_bytes(data)
            prompts = Path(tmp) / "questions.jsonl"
            argv = ["run_qwen35", "--bank", tmp, "--output", str(out),
                    "--experiment-id", "pilot-000", "--cost", "2", "--gate", "and",
                    "--framing", "gain"]
            with patch("sys.argv", argv + ["--export-prompts", str(prompts)]):
                runner.main()
            first = json.loads(prompts.read_text())
            self.assertFalse(out.exists())
            self.assertEqual(first["gate"], "and")
            run_id = first["run_id"]
            with patch("sys.argv", argv + ["--run-id", run_id, "--validate-only"]):
                runner.main()

            calls = []
            responses = iter([answer('Observe more.\n{"action":"buy"}'),
                              answer('{"action":"guess 0 2"}', "length"),
                              answer('Done.\n{"action":"guess 0 2"}')])

            @contextmanager
            def server(*args):
                def infer(prompt, choices, settings):
                    calls.append(prompt)
                    return q.interpret(next(responses), choices, 5)
                yield infer

            settings = dict(think=False, split="pilot", model="test", options=q.options(), gpu_layers="auto")
            with patch.object(q, "server", server), patch.object(runner, "settings_for", return_value=settings):
                with patch("sys.argv", argv):
                    with self.assertRaises(SystemExit):
                        runner.main()
                    self.assertFalse((out / "results.csv").exists())
                    runner.main()
                    runner.main()
                with patch("sys.argv", argv), self.assertRaises(SystemExit):
                    settings["options"]["seed"] = 43
                    runner.main()
            self.assertEqual(len(calls), 3)
            self.assertEqual(calls[0], first["prompt"])
            self.assertEqual(calls[1], calls[2])
            self.assertEqual(calls[1].count(" | "), 3)
            with (out / "results.csv").open() as f:
                row, = csv.DictReader(f)
            self.assertEqual((row["purchases"], row["observations"], row["spent"]), ("1", "2", "2"))
            trace = json.loads((out / "reasoning" / (run_id + ".json")).read_bytes())
            self.assertEqual([a["status"] for a in trace["attempts"]],
                             ["scored", "Incomplete generation: length", "scored"])
            record = json.loads((out / "runs" / (run_id + ".json")).read_bytes())
            self.assertEqual([s["attempt"] for s in record["decisions"]], [0, 2])

    def test_pinned_runtime_downloads(self):
        for system, cpu, backends in (("Windows", "AMD64", ["cpu", "cuda12", "cuda"]),
                                      ("Linux", "x86_64", ["cpu", "cuda"]),
                                      ("Darwin", "arm64", ["auto"])):
            with patch("platform.system", return_value=system), patch("platform.machine", return_value=cpu):
                for mode in backends:
                    for filename in setup.archives(mode):
                        self.assertRegex(setup.HASHES[filename], "^[a-f0-9]{64}$")

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from run_sequencing import decision, load_tasks, relevant_inputs, valid_gate


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "sequencing"


class SequencingTests(unittest.TestCase):
    def setUp(self):
        self.tasks = list(load_tasks(EXAMPLE / "manifest.json", EXAMPLE / "runs.json"))

    def test_paired_conditions_and_scoring(self):
        self.assertEqual(len(self.tasks), 10)
        for task, rows in self.tasks:
            self.assertEqual([x for x, _ in rows], [x for x, _ in self.tasks[0][1]])
            expected = [0, 2] if task["gate"] == "AND" else [0, 2, 3]
            self.assertEqual(relevant_inputs(rows), expected)
            self.assertTrue(valid_gate(task["gate"], rows))
            changed = rows.copy()
            changed[0] = (rows[0][0], 1 - rows[0][1])
            self.assertFalse(valid_gate(task["gate"], changed))

    def test_only_visible_rows_and_public_fields_reach_the_model(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)
            manifest = json.loads((EXAMPLE / "manifest.json").read_text())
            manifest["experiments"][0]["answer_key"] = "SECRET"
            runs = json.loads((EXAMPLE / "runs.json").read_text())
            runs[0]["analysis"] = "SECRET"
            runs[0]["initial_observations"] = manifest["experiments"][0]["observations"][:1]
            (path / "manifest.json").write_text(json.dumps(manifest))
            (path / "runs.json").write_text(json.dumps(runs))
            task, rows = next(load_tasks(path / "manifest.json", path / "runs.json"))
        prompt, options = decision(task, rows[:1], 0)
        self.assertIn("equally likely", prompt)
        self.assertIn(task["payoff_text"], prompt)
        self.assertNotIn("SECRET", prompt)
        self.assertNotIn("SECRET", json.dumps(task))
        self.assertEqual(prompt.count(" -> "), 2)  # heading and one row
        self.assertEqual(options["A"], {"action": "buy"})
        self.assertEqual(len(options), 7)

    def test_guess_only_after_eight_purchases(self):
        for task, rows in self.tasks:
            prompt, options = decision(task, rows[:9], 8)
            self.assertNotIn("A", options)
            self.assertEqual(len(options), 6 if task["gate"] == "AND" else 4)
            self.assertEqual(prompt.count(" -> "), 10)
            self.assertTrue(all(move["action"] == "guess" for move in options.values()))

    def test_duplicate_ids_rejected(self):
        runs = json.loads((EXAMPLE / "runs.json").read_text())
        with TemporaryDirectory() as folder:
            path = Path(folder) / "runs.json"
            path.write_text(json.dumps([runs[0], runs[0]]))
            with self.assertRaisesRegex(ValueError, "duplicate"):
                list(load_tasks(EXAMPLE / "manifest.json", path))

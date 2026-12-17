"""Terminal play for human participants, driven by scripted keyboard input."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from vat import play_human as game
from vat import run_local as local

CONDITIONS = [(0, "neutral"), (2, "gain"), (2, "loss"), (10, "gain"), (10, "loss")]


class HumanPlayTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.bank = Path(self.temp.name)
        self.out = self.bank / "P01"
        rows = [[1, 0, 0, 0], [1, 1, 0, 0], [0, 1, 1, 1]]
        trials, keys, runs = [], [], []
        for i in range(5):
            pair = dict(experiment_id=f"pilot-00{i}", gate="and")
            trials.append(dict(**pair, experiment=rows))
            keys.append(dict(**pair, outputs=[0, 1, 0], answer=[0, 1], first_solvable_purchases=1,
                             initial_evidence="partial"))
            runs += [dict(**pair, run_id=f"{i}-{cost}-{framing}", cost=cost, framing=framing,
                          initial_observations=1, max_purchases=1, reward_correct=20, reward_wrong=0,
                          payoff_text=f"Price {cost}.") for cost, framing in CONDITIONS]
        local.save(self.bank / "manifest.json", dict(trials=trials))
        local.save(self.bank / "answer_key.json", dict(trials=keys))
        local.save(self.bank / "runs.json", dict(runs=runs))

    def play(self, answers, **kwargs):
        shown = []
        def read(prompt):
            if not answers:
                raise EOFError
            return answers.pop(0)
        rows = game.session(self.bank, self.out, "P01", read=read, write=shown.append, **kwargs)
        return rows, "\n".join(map(str, shown))

    def results(self):
        with (self.out / "results.csv").open() as stream:
            return list(csv.DictReader(stream))

    def test_assignment_is_balanced_and_stable(self):
        """Each puzzle appears once and each condition once per five puzzles of a gate."""
        runs = local.json.loads((self.bank / "runs.json").read_text())["runs"]
        chosen = game.assign(runs, "P01")
        self.assertEqual(len({r["experiment_id"] for r in chosen}), 5)
        self.assertEqual(sorted((r["cost"], r["framing"]) for r in chosen), sorted(CONDITIONS))
        self.assertEqual(chosen, game.assign(runs, "P01"))

    def test_input_parsing(self):
        choices = ["buy", "guess 0 1", "guess 0 2", "guess 1 2"]
        for raw in ("0 2", "2,0", "guess 0 2", " 02 "):
            self.assertEqual(game.normalize(raw, choices, "digits"), "guess 0 2")
        self.assertEqual(game.normalize("B", choices, "digits"), "buy")
        for raw in ("0", "0 0", "0 4", "zero two", ""):
            self.assertIsNone(game.normalize(raw, choices, "digits"))
        self.assertIsNone(game.normalize("b", choices[1:], "digits"))
        named = ["guess one three", "guess two three"]
        self.assertEqual(game.normalize("1 3", named, "sentences"), "guess one three")
        self.assertEqual(game.normalize("three one", named, "sentences"), "guess one three")

    def test_session_saves_hides_answers_and_resumes(self):
        """A purchase survives a pause, unrevealed rows stay hidden and finished games are skipped."""
        rows, shown = self.play(["oops", "b"])
        self.assertEqual(rows, [])
        self.assertIn("Not a valid choice", shown)
        self.assertIn("Paused", shown)
        self.assertNotIn("0 1 1 1", shown)
        self.assertNotIn("first_solvable", shown)
        rows, shown = self.play(["0 1", "n", "0 1", "y"] + ["0 2", "y"] * 4)
        self.assertNotIn("0 1 1 1", shown)
        self.assertIn("All 5 games complete", shown)
        results = self.results()
        self.assertEqual(len(results), 5)
        self.assertEqual({r["participant"] for r in results}, {"P01"})
        first = next(r for r in results if r["purchases"] == "1")
        self.assertEqual((first["guess"], first["correct"]), ("[0, 1]", "True"))
        self.assertEqual(sum(r["correct"] == "True" for r in results), 1)
        rows, shown = self.play([])
        self.assertEqual(len(rows), 5)
        self.assertNotIn("=== Game", shown)

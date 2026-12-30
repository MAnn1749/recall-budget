import itertools
import random
import subprocess
import sys
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

from recall import Topic, Review, candidates, choose, train, plan

DAY = date(2026, 12, 30)


class PlannerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.deck = Path(tmp.name) / "deck.csv"
        self.log = Path(tmp.name) / "log.csv"
        self.deck.write_text("topic,minutes,priority\nA,5,4\nB,3,2\n")

    def fit(self, *events):
        self.log.write_text("date,topic,recalled\n" + "\n".join(events))
        return train(self.deck, self.log, DAY)

    def test_demo(self):
        output = subprocess.check_output(
            [sys.executable, "recall.py", "--day", str(DAY), "--minutes", "15"], text=True)
        self.assertEqual(output, Path("demo.txt").read_text())

    def test_exact_solution_against_all_subsets(self):
        rng = random.Random(47)
        for _ in range(100):
            items = [Review(Topic(str(i), rng.randint(1, 9), rng.randint(1, 5)),
                            rng.random()) for i in range(8)]
            budget = rng.randint(1, 24)
            picked = choose(items, budget)
            self.assertEqual(len(set(picked)), len(picked))
            self.assertLessEqual(sum(r.topic.minutes for r in picked), budget)
            optimum = max(sum(r.score for r in subset)
                          for k in range(9) for subset in itertools.combinations(items, k)
                          if sum(r.topic.minutes for r in subset) <= budget)
            self.assertAlmostEqual(sum(r.score for r in picked), optimum)

    def test_greedy_counterexample(self):
        items = [Review(Topic(name, cost, 1), risk)
                 for name, cost, risk in [('A', 6, .99), ('B', 5, .75), ('C', 5, .75)]]
        self.assertEqual([r.topic.name for r in choose(items, 10)], ['B', 'C'])

    def test_chronology_reset_and_training(self):
        first = "2026-12-01,A,1"
        last = "2026-12-10,A,0"
        topics, weights, n = self.fit(last, first)
        self.assertEqual((topics, weights, n), self.fit(first, last))
        self.assertEqual((topics["A"].streak, n), (0, 1))
        self.assertLess(weights[0], 1.5)
        self.assertGreater(self.fit(first, "2026-12-10,A,1")[1][0], 1.5)

    def test_elapsed_time_and_streak(self):
        topics, weights, _ = self.fit("2026-12-01,A,1", "2026-12-01,B,0")
        a, b = candidates(topics, weights, DAY)
        self.assertLess(a.risk, b.risk)
        later = next(candidates(topics, weights, DAY + timedelta(days=2)))
        self.assertGreater(later.risk, a.risk)

    def test_new_and_already_reviewed(self):
        topics, weights, n = self.fit("2026-12-30,A,0")
        item, = candidates(topics, weights, DAY)
        self.assertEqual((item.topic.name, item.risk, n), ('B', 1, 0))

    def test_bad_events(self):
        for event in ["2027-01-01,A,1", "2026-12-01,A,2", "2026-12-03,Z,1",
                      "bad,A,0", "2026-12-01,A,1\n2026-12-01,A,0"]:
            with self.subTest(event=event), self.assertRaises(ValueError):
                self.fit(event)

    def test_invalid_deck(self):
        for row in ["A,2,1", "C,0,3", "C,1,6", "C,1", "C,2,3,4"]:
            with self.subTest(row=row), self.assertRaises(ValueError):
                self.deck.write_text("topic,minutes,priority\nA,5,4\n" + row)
                self.fit()

    def test_budget_edges(self):
        self.fit()
        for cap in (0, 241):
            with self.assertRaises(ValueError):
                choose([], cap)
        self.assertIn("No topic fits.", list(plan(self.deck, self.log, DAY, 2)))
        self.assertEqual(len(choose([Review(Topic("A", 2, 1), 1)], 240)), 1)

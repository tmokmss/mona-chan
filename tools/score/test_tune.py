"""Private fixtures, browsers and judge calls are unnecessary for these tests."""

import copy
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import motion_search as search
import tune


def observation():
    return {
        "score": 65.0,
        "mechanics": {"status": "clear", "inverted": 0, "flags": {}},
        "holdouts": {
            "rhythm": [85] * 3,
            "drawings": [78] * 3,
            "match": [72, 76, 74],
            "appeal": [75, 78, 81],
            "match_gross": 0,
            "appeal_gross": 0,
            "unnatural": 0,
        },
    }


class TuneTests(unittest.TestCase):
    def test_structural_search(self):
        spec = {"foot": [2, 4]}
        box = {"foot.0": [1, 5], "foot.1": [4, 7]}
        self.assertEqual(search.local_bounds(spec, box, 1), box)
        self.assertEqual(
            search.local_bounds(spec, box, 0.5),
            {"foot.0": [1.5, 3.5], "foot.1": [4, 5.5]},
        )
        for radius in (-0.1, 0, 1.01):
            with self.assertRaises(ValueError):
                search.local_bounds(spec, box, radius)
        pool = {"best": (10, {"foot": [3, 6]})}
        self.assertIn((8, spec), list(search.shortlist(spec, box, pool, lambda p: 8)))

    def test_visual_schedule(self):
        fractions = tune.DEFAULT_FRACTIONS
        self.assertEqual(len(fractions), 12)
        self.assertEqual(len({round(300 * x) for x in fractions}), 12)
        with self.assertRaisesRegex(ValueError, "twelve"):
            tune.judges.sheets(
                None, None, {"duration": 5}, None, None, None, None, fractions[:-1]
            )

    def test_seeded_bounds_and_nested_params(self):
        initial = {"a": 1, "b": [0, 1]}

        def test():
            def score(x):
                self.assertTrue(0 <= x["a"] <= 1 and 0 <= x["b"][0] <= 1)
                return 90 - x["a"] + x["b"][0]

            return search.search(
                initial,
                {"a": [0, 1], "b.0": [0, 1]},
                score,
                14,
                64,
                time.monotonic() + 10,
            )

        result = test()
        self.assertEqual(result, test())
        self.assertGreater(max(v[0] for v in result.values()), 89)
        self.assertEqual(initial, {"a": 1, "b": [0, 1]})

    def test_deadline(self):
        result = search.search(
            {"a": 0.5},
            {"a": [0, 1]},
            lambda _: self.fail(),
            1,
            16,
            time.monotonic() - 1,
        )
        self.assertFalse(result)

    def test_baseline_noise_does_not_expand_on_trial(self):
        before = observation()
        after = copy.deepcopy(before)
        self.assertIn("no training gain", tune.decide(before, after))
        after["score"] += 3
        after["holdouts"]["match"] = [72] * 3
        self.assertFalse(tune.decide(before, after))
        after["holdouts"]["match"] = [20, 95, 95]
        after["holdouts"]["drawings"] = [77.99] * 3
        self.assertEqual(set(tune.decide(before, after)), {"match", "drawings"})

    def test_gross_counts_are_independent_and_block_merging(self):
        base = observation()
        base["holdouts"].update(appeal_gross=3, match_gross=1)
        candidate = copy.deepcopy(base)
        candidate["score"] += 1
        h = candidate["holdouts"]
        self.assertFalse(tune.decide(base, candidate))
        h.update(appeal_gross=1, match_gross=2)
        self.assertEqual(tune.decide(base, candidate), ["match_gross"])
        h["match_gross"] = 0
        self.assertFalse(tune.decide(base, candidate))
        self.assertEqual(tune.merge_blockers(candidate), ["appeal_gross"])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "log.md"
            tune.log_round(path, 3, base, candidate, [])
            self.assertIn("appeal_gross 1/3 match_gross 0/3", path.read_text())
        h["appeal_gross"] = 0
        self.assertFalse(tune.merge_blockers(candidate))

    def test_veto(self):
        base = observation()
        after = copy.deepcopy(base)
        after["score"] += 10
        for k in ("appeal_gross", "match_gross", "unnatural"):
            hold = copy.deepcopy(after)
            hold["holdouts"][k] = 1
            self.assertIn(k, tune.decide(base, hold))
        for flag in (
            "grip slip",
            "flat front",
            "contact trunk",
            "wing/body L",
            "web/base R",
            "tail crossed",
            "fold head",
            "limit Hand",
        ):
            after["mechanics"]["flags"] = {flag: ["test"]}
            self.assertIn(flag, tune.decide(base, after))
        self.assertIn("unchecked", tune.hard_failures({"status": "unchecked"}))

    def test_never_select_failed_geometry(self):
        proposals = {
            "choices": [
                {"score": 97, "parameters": {}},
                {"score": 87, "parameters": {}},
            ]
        }
        bad = {"status": "flagged", "flags": {"contact head": []}, "inverted": 1}
        good = {"status": "clear", "flags": {}, "inverted": 0}
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(tune, "prepare"),
            patch.object(tune, "mechanics", side_effect=[bad, good]),
        ):
            selected = tune.qualify(
                Path(tmp), proposals, 70, "", {}, "", time.monotonic() + 10
            )
            self.assertEqual(selected[1]["score"], 87)

    def test_checkpoints(self):
        state = {"accepted": 0, "misses": 0}
        self.assertFalse(tune.checkpoint(state, False))
        self.assertFalse(tune.checkpoint(state, True))
        for _ in range(2):
            self.assertFalse(tune.checkpoint(state, False))
        self.assertTrue(tune.checkpoint(state, False))
        for _ in range(3):
            self.assertFalse(tune.checkpoint(state, True))
        self.assertTrue(tune.checkpoint(state, True))

    def test_no_concurrent_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "motion.json"
            path.write_text('{"x":2}')
            with self.assertRaises(RuntimeError):
                tune.apply_parameters(path, {"x": 1}, {"x": 3})
            self.assertEqual(tune.read(path), {"x": 2})

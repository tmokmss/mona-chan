"""Orbit hold-out tests without browsers, video inputs or live judge calls."""

import copy
import unittest

import motion
import motion_views as views
import tune
from test_tune import observation


def baseline():
    cfg = views.configuration(192, motion.SCRATCH, tune.DEFAULT_FRACTIONS)
    draws = {}
    rows = {}
    for v in cfg["views"]:
        name = v["name"]
        scores = [60, 62, 64] if name == "back" else [73, 76, 79]
        draws[name] = [{"score": x, "gross": False} for x in scores]
        rows[name] = {str(i): [] for i in cfg["outlines"]}
    return cfg, draws, rows


class CameraTests(unittest.TestCase):
    def test_seeded_pairing(self):
        config, draws, rows = baseline()
        self.assertEqual(config, baseline()[0])
        other = views.configuration(193, motion.SCRATCH, tune.DEFAULT_FRACTIONS)
        self.assertNotEqual(config["views"][-1], other["views"][-1])
        self.assertEqual(config["views"][:-1], other["views"][:-1])
        self.assertEqual(len(config["stills"]), 12)
        with self.assertRaises(ValueError):
            views.reasons(
                views.summarize(draws, config, rows, 3),
                views.summarize(draws, other, rows, 3),
            )

    def test_incomplete_replay(self):
        cfg, draws, rows = baseline()
        rows["right"].popitem()
        with self.assertRaises(ValueError):
            views.summarize(draws, cfg, rows, 3)

    def test_worst_change_does_not_widen_floor(self):
        cfg, draws, rows = baseline()
        b = views.summarize(draws, cfg, rows, 3)
        self.assertEqual(b["noise"], 2)
        draws["orbit"] = [{"score": x, "gross": False} for x in [28, 61, 91]]
        self.assertEqual(views.reasons(b, views.summarize(draws, cfg, rows, 3)), [])
        draws["orbit"][0]["score"] -= 1
        self.assertEqual(
            views.reasons(b, views.summarize(draws, cfg, rows, 3)), ["worst_camera"]
        )

    def test_gross_aggregated_separately_from_single_view(self):
        cfg, draws, rows = baseline()
        before = observation()
        draws["left"][0]["gross"] = True
        before["holdouts"]["views"] = views.summarize(draws, cfg, rows, 3)
        after = copy.deepcopy(before)
        after["score"] += 1
        draws["left"][0]["gross"] = False
        draws["right"][0]["gross"] = True
        after["holdouts"]["views"] = views.summarize(draws, cfg, rows, 3)
        self.assertEqual(tune.decide(before, after), [])
        self.assertEqual(tune.merge_blockers(after), ["views_gross"])
        draws["orbit"][0]["gross"] = True
        after["holdouts"]["views"] = views.summarize(draws, cfg, rows, 3)
        self.assertEqual(tune.decide(before, after), ["views_gross"])
        after["mechanics"]["inverted"] = 1
        self.assertIn("reversal", tune.decide(before, after))

    def test_outline_flags_by_camera_and_frame(self):
        cfg, draws, rows = baseline()
        b = views.summarize(draws, cfg, rows, 3)
        t = cfg["outlines"][0]
        rows["orbit"][str(t)] = [{"kind": x} for x in ("flat", "flat", "crease")]
        a = views.summarize(draws, cfg, rows, 3)
        self.assertEqual(a["cameras"]["orbit"]["crease"], [t])
        self.assertEqual(a["cameras"]["orbit"]["flat"], [t])
        self.assertEqual(views.reasons(b, a), ["flat orbit"])
        self.assertIn("flat orbit", views.table(b, a))

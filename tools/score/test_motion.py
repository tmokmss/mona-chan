"""Synthetic tracks only. Run python3 -m unittest discover -s tools/score -p test_motion.py."""

import unittest

import motion
import numpy as np


class MotionTests(unittest.TestCase):
    def setUp(self):
        t = np.arange(121) / 30
        self.ref = {
            "time": t,
            "toe_x_H": 0.2 * np.sin(3 * t),
            "wing_tip_drop_H": 0.3 * np.cos(t),
        }
        self.ref["wing_tip_drop_H"][83:90] = np.nan
        self.rt = np.array([0.0, 0.6, 2.0, 3.7])
        self.names = ["start", "hold", "lift", "return"]

    def test_offset_and_missing_data(self):
        events = np.cumsum(np.tile([0.046, 0.053, 0.067], 17))
        self.assertAlmostEqual(
            motion.shifted_control(self.ref, self.rt, self.names, events), 100
        )
        shifted = {**self.ref, "time": self.ref["time"] + 2}
        result, _ = motion.compare(self.ref, shifted, self.rt, self.rt + 2, self.names)
        self.assertEqual(result["channels"]["wing_tip_drop_H"]["samples"], 114)
        self.assertAlmostEqual(result["phases"][-1]["error_ms"], 2000)
        self.assertEqual(result["components"]["timing"], 100)

    def test_local_warp_does_not_cancel_timing(self):
        mt = self.rt.copy()
        mt[1] += 0.25
        t = np.arange(961) / 240
        warped_time = t + np.interp(t, mt, self.rt - mt)
        model = {
            "time": t,
            "toe_x_H": 0.2 * np.sin(3 * warped_time),
            "wing_tip_drop_H": 0.3 * np.cos(warped_time),
        }
        result, _ = motion.compare(self.ref, model, self.rt, mt, self.names)
        self.assertGreater(result["components"]["rms"], 99)
        self.assertLess(result["components"]["timing"], 75)
        self.assertAlmostEqual(result["phases"][1]["error_ms"], 250)

    def test_bad_amplitude_and_jitter(self):
        model = {**self.ref, "toe_x_H": 2 * self.ref["toe_x_H"]}
        report, _ = motion.compare(self.ref, model, self.rt, self.rt, self.names)
        self.assertGreater(report["channels"]["toe_x_H"]["peak_error"], 0.19)
        x = self.ref["toe_x_H"]
        y = x + 0.01 * np.sin(2 * np.pi * 8 * self.ref["time"])
        self.assertAlmostEqual(motion.smoothness(x, x, 30)["score"], 100)
        self.assertLess(motion.smoothness(x, y, 30)["score"], 60)

    def test_sweeps_from_observed_peaks(self):
        t = np.arange(480) / motion.HZ
        model = {"time": t, "sweep": 0.03 * np.sin(2 * np.pi * 16 * t)}
        events = motion.model_events(model, 0, 2)
        self.assertEqual(len(events), 32)
        regular = motion.rhythm(events)
        irregular = motion.rhythm(events + 0.01 * np.cos(2 * np.pi * events * 8))
        self.assertLess(motion.rhythm_score(irregular, regular), 0.8)
        self.assertEqual(motion.rhythm_score(irregular, motion.rhythm([])), 0)

    def test_new_action_uses_only_selected_columns(self):
        plan = {
            "phases": [
                {"name": "dip", "signal": "head_y_H", "above": -0.8},
                {"name": "hold", "signal": "head_y_H", "above": -0.6},
            ]
        }
        t = self.ref["time"]
        track = {"time": t, "head_y_H": -1 + 0.15 * t}
        times = motion.phase_times(track, plan)
        self.assertTrue(np.all(np.diff(times) > 0))
        result, _ = motion.compare(track, track, times, times, ["dip", "hold"])
        self.assertAlmostEqual(result["score"], 100)
        self.assertNotIn("rhythm", result["components"])
        with self.assertRaisesRegex(ValueError, "Missing motion boundary"):
            motion.phase_times({**track, "head_y_H": t * 0 - 1}, plan)

    def test_native_spike_survives_low_pass(self):
        ref = {"time": self.ref["time"], "head_y_H": np.zeros(121)}
        t = np.arange(961) / 240
        model = {"time": t, "head_y_H": np.zeros(len(t))}
        model["head_y_H"][303] = 0.4
        report, curves = motion.compare(ref, model, self.rt, self.rt, self.names)
        row = report["channels"]["head_y_H"]
        self.assertAlmostEqual(row["peak_error"], 0.4)
        self.assertLess(curves["head_y_H"].max(), 0.15)
        self.assertGreater(row["model_above_nyquist_rms"], 0)

    def test_terminal_withdrawal_needs_a_full_sweep(self):
        t = np.arange(241) / motion.HZ
        model = {"time": t, "sweep": 0.03 * np.cos(2 * np.pi * 12 * t)}
        self.assertEqual(len(motion.model_events(model, 0, 1)), 12)
        self.assertEqual(len(motion.model_events(model, 0, 0.98)), 11)

    def test_slow_entry_cannot_hide_frozen_strokes(self):
        time = np.arange(121) / 30
        t = np.arange(961) / 240
        names = ["reach", "strokes", "release", "recovery"]
        ref = {"time": time, "toe_x_H": 0.08 * np.sin(2 * np.pi * 18 * time)}
        model = {"time": t, "toe_x_H": 0.08 * np.sin(2 * np.pi * 18 * t)}
        events = np.cumsum(np.tile([0.045, 0.055, 0.066], 14)) + 0.6
        result, curves = motion.compare(
            ref, model, self.rt, self.rt, names, (events, events)
        )
        self.assertGreater(result["components"]["smoothness"], 99)
        # Both are observed snapshots. 18 Hz aliases to 12 in the plot.
        self.assertGreater(np.std(curves["toe_x_H"][30:55]), 0.05)
        self.assertLess(motion.frozen_control(ref, self.rt, names, events), 10)
        self.assertAlmostEqual(motion.shifted_control(ref, self.rt, names, events), 100)
        unvarying = np.linspace(events[0], events[-1], len(events))
        bad, _ = motion.compare(
            ref, model, self.rt, self.rt, names, (events, unvarying)
        )
        self.assertLess(bad["score"], result["score"] - 15)

    def test_outward_stroke_is_not_release(self):
        t = np.arange(240) / 240
        track = {
            "time": t,
            "gap": np.where(((t > 0.3) & (t < 0.35)) | (t >= 0.75), 0.11, 0),
        }
        rule = next(p for p in motion.SCRATCH["phases"] if p["name"] == "release")
        self.assertAlmostEqual(motion.phase_times(track, {"phases": [rule]})[0], 0.75)

"""Scratch mechanics must veto a trial independently of the target error."""

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import motion
import tune


class ContactGate(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.path = self.folder / "rig-scratch.json"
        self.solid = {
            "ticks": 1200,
            "failed_ticks": 0,
            "crossings": 0,
            "shaft_triangles": 1,
            "shaft_crossings": 0,
            "inside": 0,
            "flags": [],
            "parts": {},
        }
        self.scratch = {
            "ticks": 1200,
            "foot": {"flags": [], "worst": {"max_gap": 0}},
            "max_slip": 0,
            "solid": self.solid,
        }

    def gate(self):
        self.path.write_text(
            json.dumps(
                {
                    "units": "GLB",
                    "errors": [],
                    "samples": {"rest": {"flags": ["volume head"], "inverted": 0}},
                    "scratch": self.scratch,
                }
            )
        )
        return tune.mechanics(self.folder, motion.SCRATCH, 10)

    def test_zero_target_gap_and_clear_skin(self):
        self.assertEqual(self.gate()["blocking"], [])

    def test_nonleading_digit_is_a_hard_failure(self):
        for channel, bone in [("inside", "Claw2L"), ("crossings", "Toe1_1R")]:
            with self.subTest(channel=channel):
                self.solid[channel] = 1
                self.solid["parts"] = {bone: {channel: 1}}
                gate = self.gate()
                self.assertEqual(gate["blocking"], ["digit penetration"])
                self.assertEqual(gate["flags"]["digit penetration"], [bone])
                self.solid[channel] = 0

    def test_partial_and_old_reports_fail_closed(self):
        self.solid["ticks"] -= 1
        self.assertIn("incomplete digit check", self.gate()["blocking"])
        del self.scratch["solid"]
        self.assertIn("incomplete digit check", self.gate()["blocking"])

    def test_blade_contact_and_missing_shank_measurement(self):
        self.solid["shaft_crossings"] = 1
        self.assertIn("digit penetration", self.gate()["blocking"])
        del self.solid["shaft_crossings"]
        self.assertIn("incomplete digit check", self.gate()["blocking"])

    @patch("tune.subprocess.run")
    def test_rig_veto_is_distinct_from_a_crash(self, run):
        self.solid.update(failed_ticks=1, flags=["digit penetration"])
        self.gate()
        run.return_value = subprocess.CompletedProcess([], 3)
        tune.judge("rig.py", self.folder, self.folder, ["--scratch"])
        run.return_value = subprocess.CompletedProcess([], 1)
        with self.assertRaises(subprocess.CalledProcessError):
            tune.judge("rig.py", self.folder, self.folder, ["--scratch"])

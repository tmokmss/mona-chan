"""Regression checks for the rig diagnostics. No renderer or photographs needed."""

import unittest

import numpy as np
from rig import Region, profile


class RigTests(unittest.TestCase):
    def test_flank(self):
        angle = np.linspace(-1.2, 1.2, 500)
        egg = np.stack([np.cos(angle) * 80, np.sin(angle) * 100], axis=1)
        self.assertEqual(profile(egg, 200), [])
        # Clip a flank, then lean the whole body. The cut should still be
        # detected even when it no longer lines up with a screen axis.
        egg[:, 0] = np.minimum(egg[:, 0], 65)
        lean = np.array([[0.8, -0.6], [0.6, 0.8]])
        flags = profile(egg @ lean, 200)
        self.assertTrue(any(f['kind'] == 'flat' and f['fraction'] > 0.5 for f in flags))

    def test_crease(self):
        y = np.linspace(-60, 60, 301)
        flags = profile(np.stack([80 - abs(y), y], axis=1), 200)
        self.assertTrue(any(f['kind'] == 'crease' for f in flags))

    def test_open_cut_and_rigid_turn(self):
        vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        # Tetrahedron missing the face opposite the origin.
        faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2]])
        part = Region(faces, vertices)
        rotation = np.diag([-1.0, 1.0, -1.0])
        normal, _, volume = part.measure(vertices)
        moved, _, other = part.measure(vertices @ rotation + [0.5, 2.0, -1.0])
        self.assertAlmostEqual(volume, 1 / 6)
        self.assertAlmostEqual(volume, other)
        np.testing.assert_allclose(moved, normal @ rotation)
        self.assertIsNone(Region(faces, vertices, sheet=True).measure(vertices)[2])


if __name__ == '__main__':
    unittest.main()

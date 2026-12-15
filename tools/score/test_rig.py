"""Regression checks for the rig diagnostics. No renderer or photographs needed."""

import unittest

import numpy as np
from rig import Region, orientation_checks, profile
from wing_contacts import contacts, crossings, tail_contacts


class RigTests(unittest.TestCase):
    def test_triangle_crossings_ignore_parallel_overlap_and_edge_touches(self):
        a = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]])
        b = np.array([[[0.2, 0.2, -0.1], [0.2, 0.3, 0.1], [0.3, 0.2, 0.1]]])
        cases = np.concatenate([a + [0, 0, 0.01], b, b + [0.62, 0.62, 0], b + [0, 0, 0.1]])
        self.assertEqual(crossings(a, cases).tolist(), [[0, 1]])
        self.assertEqual(crossings(cases, a).tolist(), [[1, 0]])

    def test_web_through_another_root(self):
        grid = np.arange(20).reshape(2, 5, 2)
        faces = np.array([[0, 1, 2], [16, 17, 18]])
        points = np.zeros((23, 3))
        points[faces[0]] = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
        points[faces[1]] = [[0.2, 0.2, -0.1], [0.2, 0.3, 0.1], [0.3, 0.2, 0.1]]
        torso = np.array([[20, 21, 22]])
        points[torso[0]] = points[faces[0]] + [0, 0, 0.05]
        result = contacts(points, torso, faces, grid)
        self.assertEqual(result['base_pairs'], [[0, 1]])
        self.assertEqual(result['body_cards'], [1])
        points[faces[1], 2] += 1
        result = contacts(points, torso, faces, grid)
        self.assertEqual(result['base_pairs'], [])
        self.assertEqual(result['body_crossings'], 0)

    def test_rectrix_intersection_in_distal_web_and_both_adjacent_meshes(self):
        faces = np.array([[3, 4, 5], [6, 7, 8], [15, 16, 17]])
        points = np.zeros((24, 3))
        points[faces[0]] = [[4, 0, 0], [5, 0, 0], [4, 1, 0]]
        points[faces[1]] = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
        points[faces[2]] = [[0.2, 0.2, -0.1], [0.2, 0.3, 0.1], [0.3, 0.2, 0.1]]
        torso, wings = np.array([[18, 19, 20]]), np.array([[21, 22, 23]])
        points[torso[0]] = points[faces[1]] + [0, 0, 0.05]
        points[wings[0]] = points[faces[1]] - [0, 0, 0.05]
        info = {'stride': 9, 'feathers': ['Tail0', 'Under0']}
        hit = tail_contacts(points, torso, wings, faces, info)
        self.assertEqual(hit['feather_pairs'], [['Tail0', 'Under0']])
        self.assertEqual(hit['body_feathers'], ['Under0'])
        self.assertEqual(hit['wing_crossings'], 1)
        points[faces[2], 2] += 1
        clear = tail_contacts(points, torso, wings, faces, info)
        self.assertEqual(clear['feather_pairs'], [])
        self.assertEqual(clear['locations'], [])

    def test_contact_needs_more_than_one_accurate_claw(self):
        contact = {
            'samples': 3,
            'max_gap': 1e-7,
            'nearest_margin': 0.09,
            'pad_above_ankle': 0.21,
            'tips_above_pad': 0.2,
            'second_tip_gap': 0.03,
            'hallux_offset': 0.04,
        }
        self.assertFalse(orientation_checks([contact])['flags'])
        self.assertEqual(orientation_checks([contact, {'samples': 0}])['flags'], ['missing_contact'])
        for key, value in [
            ('max_gap', 0.04),
            ('pad_above_ankle', -0.02),
            ('tips_above_pad', -0.03),
            ('nearest_margin', -0.01),
            ('second_tip_gap', 0.07),
            ('hallux_offset', 0.17),
        ]:
            with self.subTest(key=key):
                result = orientation_checks([contact, {**contact, key: value}])
                self.assertEqual(result['flags'], [key])
                self.assertEqual(result['failed_strokes'][key], [2])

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

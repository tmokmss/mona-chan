"""Regression checks for the rig diagnostics. No renderer or photographs needed."""

import base64
import unittest

import numpy as np
from rig import (
    TAIL_LIMITS,
    Region,
    column_length,
    fan_ledge,
    join_contrast,
    orientation_checks,
    profile,
    root_gaps,
    tail_checks,
)
from scipy.spatial.transform import Rotation
from wing_contacts import contacts, crossings, tail_contacts


class RigTests(unittest.TestCase):
    def test_fan_outline_rejects_a_ledge_on_either_side(self):
        faces = np.array([[0, 1, 2], [0, 2, 3]])
        for sign in (-1, 1):
            # The first edge is the exposed shoulder of a stepped fan.
            xy = np.array([[.09, .12], [.18, .12], [.32, .42], [.09, .50]])
            xy[:, 0] *= sign
            self.assertGreater(fan_ledge(xy, faces, .11), .06)
            xy[1, 1] = .23
            self.assertLess(fan_ledge(xy, faces, .11), .01)

    def test_rump_edge_detects_a_step_and_a_row_of_ticks(self):
        # Fine grain running along the tail is benign. Interrupt it
        # across the width, first uniformly and then with zero net step.
        grain = np.tile(32 + 4*np.sin(np.arange(100)), (100, 1))
        clear = join_contrast(grain)
        self.assertEqual((clear['brightness_step'], clear['edge_fraction']), (0., 0.))
        step = grain.copy()
        step[50:] += 7
        self.assertGreater(join_contrast(step)['brightness_step'], TAIL_LIMITS['brightness_step'])
        grain[50:58] += np.tile(np.repeat([-8, 8], 5), 10)
        ticks = join_contrast(grain)
        self.assertLess(ticks['brightness_step'], TAIL_LIMITS['brightness_step'])
        self.assertGreater(ticks['edge_fraction'], TAIL_LIMITS['edge_fraction'])

    def test_tail_columns_and_flush_insertions(self):
        disk = np.array([[[0, 0, 0], [1, 0, 0], [0, 1, 0]]])
        # Closest approach to the interior, edge and corner respectively.
        pts = np.array([[.3, .3, .00013], [.5, -.02, 0], [-.3, -.4, 0]])
        np.testing.assert_allclose(root_gaps(pts, disk), [.00013, .02, .5])

        faces = np.array([[0, 1, 2], [0, 2, 3]])
        xy = np.array([[0, -.1], [.10, -.1], [.10, .1], [0, .1],
                       [.09, -.08], [.40, -.35], [.40, .35], [.09, .08]])
        self.assertGreater(column_length(xy, faces, faces+4, .03), .05)
        # A flare from the belly itself should interrupt the two parallel edges.
        xy[[1, 2], 1] *= .5
        self.assertLess(column_length(xy, faces, faces+4, .03, True), .02)
        # A layer of coverts can hide the solid yet still form a column.
        xy[[4, 7], 0] = 0
        xy[4:, 1] = [-.12, -.12, .12, .12]
        self.assertEqual(column_length(xy, faces, faces+4, .03), 0.)
        self.assertGreater(column_length(xy, faces, faces+4, .03, True), .1)

    def test_tail_follows_hinges_and_detects_a_bent_shaft_or_frozen_coverts(self):
        names = [f'Tail{i}' for i in range(12)] + ['Upper0', 'Upper8', 'Under0', 'Under8']
        bones = names + ['Pygostyle']
        info = {'feathers': names, 'columns': 3, 'normal': [0., 1., 0.]}
        # A two-sided shell with three stations, centre column on the shaft.
        x, y, z = np.meshgrid([-.004, 0., .004], [-.001, .001], [0., -.25, -.5])
        web = np.stack((x, y, z), -1).transpose(0, 2, 1, 3).reshape(-1, 3)
        faces = np.array([[0, 1, 3], [1, 4, 3]])
        angles = np.r_[np.linspace(.5, -.5, 12), [.4, -.4]*2, 0.]

        def sample(amount, bend=False, fixed=False, detached=False, wider=False):
            matrix = Rotation.from_rotvec(np.c_[angles*0, angles*amount, angles*0]).as_matrix()
            transforms = np.tile(np.eye(4), (len(bones), 1, 1))
            transforms[:, :3, :3] = matrix
            verts = web @ matrix[:-1].transpose(0, 2, 1)
            if bend:
                verts[2, [4, 13], 0] += .035
            if wider:
                verts[5, [3, 12], 0] -= .004
            if detached:
                verts[3, :, 2] += .08
            if fixed:
                verts[12:] = web
            return {
                'pygostyleTip': [0.]*3,
                'points': dict.fromkeys(bones, [0.]*3),
                'transforms': transforms.transpose(0, 2, 1),
                'vertices': {'Rectrices': base64.b64encode(verts.astype('<f4').tobytes())},
            }

        def flags(**kwargs):
            return tail_checks(info, faces, bones, sample(0), sample(1, **kwargs), True)[0]['flags']

        self.assertEqual(flags(), [])
        self.assertIn('rigid_error', flags(bend=True))
        self.assertIn('gap_variation_deg', flags(bend=True))
        self.assertIn('shaft_deviation', flags(bend=True))
        self.assertIn('shape_error', flags(wider=True))
        self.assertNotIn('shaft_deviation', flags(wider=True))
        self.assertIn('coverts', flags(fixed=True))
        self.assertIn('root_radius', flags(detached=True))
        self.assertIn('pin_error', flags(detached=True))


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

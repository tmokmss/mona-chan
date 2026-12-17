"""Deterministic deformation review. Run python3 tools/score/rig.py.

All distances are in GLB units. Diagnostic limits are review prompts, not
measurements of the bird. See rig.json for the sampling schedule and units.
The checker uses the same dependencies as score.py and never edits the page.
"""

import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from score import GL_ARGS, HERE, prep, still_pose
from wing_contacts import contacts, tail_contacts

# Include the four drawings, the short load/release transitions and the
# late stretch where the throat and leading claw come closest to the breast.
SCRATCH_FRAMES = (
    10,
    11,
    20,
    24,
    37,
    42,
    44,
    46,
    53,
    72,
    83,
    95,
    110,
    131,
    158,
    180,
    *range(189, 202, 3),
    *range(213, 235, 3),
    248,
    252,
    255,
    258,
    260,
    262,
    266,
    270,
    274,
    287,
    300,
)
SIZE = 640
CAMERAS = ('front', 'side', 'back')
LABELS = {
    'turnL': 'Turn left',
    'turnR': 'Turn right',
    'breast': 'Bow to breast',
    'droop': 'Wing droop',
    'lift': 'Wing lift',
    'spread': 'Spread',
    'chin': 'Foot to chin',
    'stand': 'One foot',
    'fan': 'Tail fan',
    'flick': 'Tail flick',
    **{f'fan_{n}': f'Fan {n}%' for n in (15, 33, 50, 75)},
    **{f'spread_{n}': f'Spread {n}%' for n in (15, 33, 50, 75)},
}
# (action, 60 Hz ticks since last sample, name). Empty names only advance time.
MOTIONS = [
    ('reset', 90, ''),
    ('glance', 40, 'glance'),
    ('tilt', 40, 'tilt'),
    ('level', 40, ''),
    ('blink', 2, 'blink_rise'),
    ('', 2, 'blink'),
    ('', 3, 'blink_return'),
    ('', 33, ''),
    ('bYawn', 40, 'yawn_open'),
    ('', 27, 'yawn'),
    ('', 50, 'yawn_close'),
    ('', 75, ''),
    ('bSleep', 90, 'drowsy'),
    ('', 210, 'sleep'),
    ('bSleep', 20, 'wake'),
    ('', 100, ''),
    ('bFuku', 100, 'puff'),
    ('wind', 60, 'wind'),
    ('calm', 35, ''),
    ('pet', 2, 'pet'),
    ('bFuku', 120, ''),
    ('bShake', 25, 'shake_start'),
    ('', 7, 'shake_left'),
    ('', 2, 'shake_right'),
    ('', 16, 'shake_end'),
    ('', 95, ''),
    ('bHop', 6, 'hop_up'),
    ('', 7, 'hop_turn'),
    ('', 7, 'hop_down'),
    ('', 53, 'land'),
]
# Local angular excursion from bind, except for skull orientation in trunk space.
LIMITS = {
    'Neck': 95,
    'Humerus': 145,
    'Ulna': 160,
    'Hand': 155,
    'Femur': 125,
    'Tibiotarsus': 145,
    'Tarsus': 155,
    'Pad': 160,
    'Toe': 110,
    'Claw': 95,
    'Pygostyle': 40,
    'Tail': 65,
    'Covert': 45,
    'Trunk': 26,
    'Pelvis': 35,
    'Skull': 180,
    'UpperBill': 15,
    'Mandible': 26,
}
FLAT_LENGTH, FLAT_RMS, CREASE, DEPTH, VOLUME = 0.32, 0.00165, 36, 0.025, 15


def array(text, dtype='<f4', cols=3):
    return np.frombuffer(base64.b64decode(text), dtype).reshape(-1, cols)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1.0e-12)


def profile(xy, height):
    """Trace an ordered boundary in arc length, independent of lean and zoom."""
    if len(xy) < 4:
        return []
    dist = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    s = np.arange(0, dist[-1], height / 200)
    if len(s) < 20:
        return []
    path = np.stack([np.interp(s, dist, x) for x in xy.T], axis=1)
    path = ndi.gaussian_filter1d(path, 2, axis=0)
    flags = []
    # Fit lines with perpendicular residuals. A long shallow arc alone
    # isn't a slab: the slope must also stay nearly constant throughout.
    k = round(200 * FLAT_LENGTH)
    if len(path) >= k:
        windows = np.lib.stride_tricks.sliding_window_view(path, k, axis=0)
        centered = windows - windows.mean(axis=2, keepdims=True)
        val, axes = np.linalg.eigh(centered @ centered.transpose(0, 2, 1) / k)
        rms = np.sqrt(np.maximum(0, val[:, 0])) / height
        along = np.einsum('ij,ijk->ik', axes[:, :, 0], centered)
        variation = np.abs(np.diff(along[:, ::9], axis=1)).max(axis=1) / height
        good = (rms < FLAT_RMS) & (variation < 0.0056)
        for (sl,) in ndi.find_objects(ndi.label(good)[0]):
            i, j = sl.start, sl.stop + k - 2
            flags.append(
                {
                    'kind': 'flat',
                    'fraction': round((j - i) / 200, 3),
                    'rms': round(float(rms[sl].min()), 5),
                    'xy': path[[i, j]].round(1).tolist(),
                }
            )
    u = unit(path[8:] - path[:-8])
    angle = np.degrees(np.arccos(np.clip((u[8:] * u[:-8]).sum(axis=1), -1, 1)))
    for (sl,) in ndi.find_objects(ndi.label(angle > CREASE)[0]):
        i = sl.start + int(np.argmax(angle[sl]))
        flags.append(
            {
                'kind': 'crease',
                'angle': round(float(angle[i]), 1),
                'xy': path[[i, i + 8, i + 16]].round(1).tolist(),
            }
        )
    return flags


def project(p, matrix):
    h = np.asarray(matrix).reshape(4, 4)
    q = p @ h[:3] + h[3]
    return (q[:, :2] / q[:, 3:] + [1, -1]) * [SIZE / 2, -SIZE / 2]


def outline(points, edges, eligible, matrix, height):
    """Project the isolated feather envelope, including the newly exposed
    flank. Take exact scanline intersections, not the convex hull. Omit
    the head, tail and artificial cut ends from the measured runs."""
    xy = project(points, matrix)
    flags = []
    for axis in (0, 1):
        a, b = xy[edges].transpose(1, 0, 2)
        lo = np.ceil(np.minimum(a[:, axis], b[:, axis])).astype(int)
        n = np.ceil(np.maximum(a[:, axis], b[:, axis])).astype(int) - lo
        j = np.repeat(np.arange(len(edges)), n)
        x = lo[j] + np.arange(len(j)) - (n.cumsum() - n)[j]
        r = (x - a[j, axis]) / (b[j, axis] - a[j, axis])
        y = (1 - r) * a[j, 1 - axis] + r * b[j, 1 - axis]
        x -= x.min()
        for sign in (-1, 1):
            vals = np.full(x.max() + 1, -np.inf)
            np.maximum.at(vals, x, y * sign)
            coords = np.column_stack((np.arange(len(vals)) + lo.min(), vals * sign))
            if axis:
                coords = coords[:, ::-1]
            # Cropping avoids mistaking the closing seam itself for a flat flank.
            winner = np.zeros(len(vals), int)
            idx = vals[x] == y * sign
            winner[x[idx]] = j[idx]
            use = np.isfinite(vals) & eligible[winner]
            jump = np.abs(np.diff(vals)) > 0.04 * height
            use[1:] &= ~jump
            use[:6] = use[-6:] = False
            for (sl,) in ndi.find_objects(ndi.label(use)[0]):
                for flag in profile(coords[sl], height):
                    if not any(
                        f['kind'] == flag['kind']
                        and np.linalg.norm(np.mean(f['xy'], axis=0) - np.mean(flag['xy'], axis=0))
                        < height * 0.055
                        for f in flags
                    ):
                        flags.append(flag)
    return flags


class Region:
    """Close each cut loop with a centroid fan. Use the same topology for
    every pose. Independently translating or rotating a region preserves volume."""

    def __init__(self, faces, rest, sheet=False):
        self.f = faces
        self.sheet = sheet
        self.loops = []
        if sheet:
            return
        # Weld UV duplicates for boundary detection only.
        verts = np.unique(faces.ravel())
        _, welded = np.unique(rest[verts].round(5), axis=0, return_inverse=True)
        edges = np.vstack([faces[:, [i, (i + 1) % 3]] for i in range(3)])
        ids = welded.ravel()[np.searchsorted(verts, edges)]
        key = np.min(ids, axis=1) * len(rest) + np.max(ids, axis=1)
        _, first, count = np.unique(key, return_index=True, return_counts=True)
        boundary = first[count == 1]
        graph = {}
        for i in boundary:
            for v in ids[i]:
                graph.setdefault(v, []).append(i)
        left = set(boundary)
        while left:
            todo, loop = [min(left)], []
            while todo:
                k = todo.pop()
                if k not in left:
                    continue
                left.remove(k)
                loop.append(k)
                for v in ids[k]:
                    todo.extend(graph[v])
            self.loops.append(edges[loop])

    def measure(self, p):
        a, b, c = p[self.f].transpose(1, 0, 2)
        cross = np.cross(b - a, c - a)
        area = np.linalg.norm(cross, axis=1)
        if self.sheet:
            return cross, area, None
        six = np.einsum('ij,ij->', a, cross)
        for edges in self.loops:
            a, b = p[edges].transpose(1, 0, 2)
            six += np.cross(b, a).sum(axis=0) @ a.mean(axis=0)
        return cross, area, abs(float(six / 6))


class BodyField:
    """Sample mona-sdf.bin in sculpt coordinates. Transport the query with
    the nearest trunk patch and subtract its grid bias. Restrict queries
    to the trunk side of the neck and tail cuts (no self-test on the head)."""

    def __init__(self, folder, trunk, source, raw):
        meta = json.loads((folder / 'mona.json').read_text())['sdf']
        self.origin, self.step = np.array(meta['origin']), meta['step']
        self.grid = np.fromfile(folder / 'mona-sdf.bin', np.int8).reshape(meta['size'][::-1]) * meta['unit']
        # Original sculpt coordinates as decoded by GLTFLoader, before
        # inflation. Buffer offsets in a compressed GLB are virtual.
        self.trunk = np.unique(trunk)
        self.base = raw[source[self.trunk]]
        self.bias = self.sample(self.base)

    def sample(self, points):
        xyz = (points - self.origin) / self.step
        return ndi.map_coordinates(self.grid, xyz.T[::-1], order=1, mode='nearest')

    def distances(self, surface, probes):
        skin = surface[self.trunk]
        _, idx = cKDTree(skin).query(probes)
        delta = probes - skin[idx]
        ref = self.base[idx]
        sd = self.sample(ref + delta) - self.bias[idx]
        # Beyond the neck socket or the tail root, a negative value would
        # measure a probe against the original head or tail.
        cap = (probes[:, 1] + 0.72 * probes[:, 2] - 0.686) / 1.232
        return np.maximum(np.maximum(sd, cap), -0.45 - probes[:, 2])


# Distances in the bind frame. The socket row fits across a small fraction of
# the rump. Test posed vertices, including any page-side vertex corrections.
TAIL_LIMITS = {
    'root_radius': .045, 'pin_error': .002, 'rigid_error': .0002,
    'gap_variation_deg': 1., 'ledge_length': .032, 'ledge_rise': .003,
    'min_covert_follow': .35, 'shaft_deviation': .00002, 'shape_error': .00002,
    'root_body_gap': .001, 'column_length': .032,
    'brightness_step': 1.8, 'edge_fraction': .32,
}


def shaft_shape(web, shafts, cols):
    """Measure straightness in 3D, then compare *both* faces in a local
    orthonormal frame. No fitting of scale, taper or station spacing."""
    def unit(v):
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)

    axis = shafts[:, -1] - shafts[:, 0]
    along = unit(axis)
    offsets = shafts - shafts[:, :1]
    bow = np.linalg.norm(np.cross(offsets, along[:, None]), axis=-1).max(axis=1)
    surface = web.reshape(len(web), 2, -1, cols, 3).mean(axis=1)
    row = surface[:, surface.shape[1]//2]
    up = unit(np.cross(row[:, -1] - row[:, 0], along))
    frame = np.stack((np.cross(along, up), up, along), axis=-1)
    local = (web - shafts[:, :1]) @ frame
    error = np.linalg.norm(local-local[:1], axis=-1).max(axis=1)
    return {
        'shaft_deviation': float(bow.max()),
        'shaft_deviations': bow.tolist(),
        'shaft_lengths': np.linalg.norm(axis, axis=1).astype(float).round(7).tolist(),
        'shape_error': float(error.max()),
        'shape_errors': error.tolist(),
    }


def root_gaps(roots, triangles):
    """Exact point-to-triangle distance on the posed rump, including
    the interiors of the triangles that close the insertion disk."""
    a, b, c = triangles.astype(float, copy=False).transpose(1, 0, 2)
    normal = np.cross(b-a, c-a)
    area = np.linalg.norm(normal, axis=1)
    normal /= np.maximum(1e-20, area[:, None])
    inside = area[None, :] > 1e-20
    best = np.full((len(roots), len(a)), np.inf)
    for u, v in ((a, b), (b, c), (c, a)):
        edge, rel = v-u, roots[:, None]-u
        inside = inside & (np.einsum('ijk,jk->ij', rel, np.cross(normal, edge)) >= 0)
        t = np.einsum('ijk,jk->ij', rel, edge)/np.maximum(1e-20, (edge*edge).sum(axis=1))
        best = np.minimum(best, np.linalg.norm(rel - t.clip(0, 1)[..., None]*edge, axis=2))
    plane = abs(np.einsum('ijk,jk->ij', roots[:, None]-a, normal))
    return np.where(inside, plane, best).min(axis=1)


def slice_edges(xy, faces, first, last, step=.001):
    """Sample the lower and upper outlines on a shared integer grid."""
    edges = np.vstack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    a, b = xy[edges].transpose(1, 0, 2)
    width = b[:, 0] - a[:, 0]
    lo = np.maximum(first, np.ceil(np.minimum(a[:, 0], b[:, 0])/step).astype(int))
    hi = np.minimum(last, np.floor(np.maximum(a[:, 0], b[:, 0])/step).astype(int))
    counts = np.where(abs(width) > 1e-9, np.maximum(0, hi-lo+1), 0)
    i = np.repeat(np.arange(len(counts)), counts)
    x = np.arange(len(i)) + (lo + counts - counts.cumsum())[i]
    y = a[i, 1] + (x*step - a[i, 0]) * (b[i, 1] - a[i, 1])/width[i]
    left = np.full(last-first+1, np.inf)
    right = -left
    np.minimum.at(left, x-first, y)
    np.maximum.at(right, x-first, y)
    return np.stack((left, right), axis=1)


def join_contrast(luma):
    """A flat step changes the signed row mean. A comb of alternating
    bright and dark edges can cancel in the mean, so also measure the
    fraction of the width with a coincident horizontal edge."""
    blurred = ndi.gaussian_filter(luma.astype(float), (1.25, .68))
    delta = blurred[6:] - blurred[:-6]
    steps = abs(delta.mean(axis=1))
    coverage = (abs(delta) >= 3).mean(axis=1)
    return {
        'brightness_step': round(float(steps.max()), 3),
        'edge_fraction': round(float(coverage.max()), 3),
        'step_row': int(steps.argmax())+3,
        'edge_row': int(coverage.argmax())+3,
    }


def tail_join(view, roots):
    """Follow the insertion row as it pitches. Stay inside the central
    feather tract, clear of the pale flanks, feet and perch."""
    center = roots.mean(axis=0)
    xy = project(np.array([center, center+[.06, 0, 0]]), view['clip'])
    x, y = np.rint(xy[0]).astype(int)
    radius = round(float(np.linalg.norm(xy[1]-xy[0])))
    box = [int(x-radius), int(y-radius), int(x+radius), int(y+radius)]
    image = Image.open(io.BytesIO(base64.b64decode(view['png']))).convert('L')
    window = np.asarray(image.crop(box))
    metrics = join_contrast(window)
    return dict(metrics, box=box)


def column_length(xy, rump, feathers, start, full_fan=False):
    """Each margin may drift at most .006 across a parallel-sided run.
    When fully open also test the combined outline through the proximal
    half of the fan, so coverts hiding a straight tube still count."""
    first = int(np.ceil(start*1000))
    end = xy[rump, 0].max(initial=start)
    if full_fan:
        end = max(end, (start + xy[feathers, 0].max())/2)
    last = int(np.floor(end*1000))
    if last <= first:
        return 0.
    solid = slice_edges(xy, rump, first, last)
    web = slice_edges(xy, feathers, first, last)
    if full_fan:
        margins = np.c_[np.minimum(solid[:, 0], web[:, 0]), np.maximum(solid[:, 1], web[:, 1])]
    else:
        # A folded stack can have parallel sides. Only flag exposed tissue.
        margins = solid
        margins[(web[:, 0] <= solid[:, 0]) | (web[:, 1] >= solid[:, 1])] = np.nan
    left = longest = 0
    for right, pair in enumerate(margins):
        if not np.isfinite(pair).all():
            left = right + 1
            continue
        while np.ptp(margins[left:right+1], axis=0).max() > .006:
            left += 1
        longest = max(longest, right-left)
    return longest/1000


def attachment(p, roots, rump, wings, feathers, full_fan):
    gaps = root_gaps(roots, p[rump])
    columns = {}
    # The patch starts on the broad belly, well forward of the folded
    # wings' tips. Its seam against the flank is not a free tail edge,
    # even where it projects below the wings in the rear view.
    past_tips = rump[p[rump, 2].mean(axis=1) < p[wings, 2].min()]
    for view, axis in [('rear', 1), ('top', 2)]:
        xy = np.column_stack((-p[:, axis], p[:, 0]))
        columns[view] = column_length(xy, past_tips, feathers, xy[wings, 0].max(), full_fan)
    return {
        'root_body_gap': float(gaps.max()),
        'root_body_gaps': gaps.round(7).tolist(),
        'column_length': max(columns.values()),
        'columns': columns,
    }


def fan_ledge(xy, faces, start):
    """Longest near-horizontal run on either exposed leading edge.

    Slice the projected triangles every 0.001 model units. The smallest
    longitudinal coordinate on a slice belongs to an edge. Ignore the
    central strip hidden by the rump and test both sides independently.
    """
    step = .001
    extent = int(np.ceil(np.max(abs(xy[:, 0]))/step))
    outline = slice_edges(xy, faces, -extent, extent, step)[:, 0]
    longest = 0
    for side in (outline[extent:], outline[extent::-1]):
        y = side[int(np.ceil(start/step)):]
        left = 0
        for right in range(len(y)):
            if not np.isfinite(y[right]):
                left = right + 1
                continue
            while np.ptp(y[left:right+1]) > TAIL_LIMITS['ledge_rise']:
                left += 1
            longest = max(longest, right-left)
    return round(longest*step, 5)


def tail_checks(info, faces, bones, bind, posed, fan):
    """Compare all 12 rigid shells with the bone transforms, then inspect
    the shaft tangents and the projected silhouette in pygostyle space."""
    names = info['feathers']
    ids = [names.index(f'Tail{i}') for i in range(12)]
    cols = info['columns']
    across = [1., 0., 0.]
    axes = np.array([across, np.cross(info['normal'], across)])
    samples = []
    for data in [bind, posed]:
        xyz = array(data['vertices']['Rectrices']).reshape(len(names), -1, 3)
        matrices = np.array(data['transforms']).reshape(-1, 4, 4).transpose(0, 2, 1)
        plane = matrices[bones.index('Pygostyle'), :3, :3] @ axes.T
        tip = np.array(data.get('fanSocket', data['pygostyleTip']))
        xy = (xyz - tip) @ plane
        # Midpoints of the dorsal/ventral rachis vertices at each station.
        shafts = xyz.reshape(len(names), 2, -1, cols, 3)[:, :, :, cols//2].mean(axis=1)
        samples.append((xyz, matrices, xy, shafts, (shafts-tip) @ plane))

    rest, base, folded, _, neutral = samples[0]
    shell, posed_matrices, xy, shafts, lines = samples[1]
    roots = shafts[ids, 0]
    tail_bones = [bones.index(names[i]) for i in ids]
    pivots = np.array([posed['points'][names[i]] for i in ids])
    transform = posed_matrices[tail_bones] @ np.linalg.inv(base[tail_bones])
    expected = rest[ids] @ transform[:, :3, :3].transpose(0, 2, 1) + transform[:, None, :3, 3]
    tangent = np.diff(lines[ids], axis=1)
    direction = np.arctan2(tangent[..., 0], tangent[..., 1])
    gaps = np.degrees(np.diff(np.unwrap(direction, axis=1), axis=0))
    radius = np.linalg.norm(roots - posed.get('fanSocket', posed['pygostyleTip']), axis=1)
    result = {
        **shaft_shape(shell[ids], shafts[ids], cols),
        'root_radius': float(radius.max()),
        'root_radii': radius.round(6).tolist(),
        'pin_error': float(np.linalg.norm(roots-pivots, axis=1).max()),
        'rigid_error': float(np.linalg.norm(shell[ids]-expected, axis=2).max()),
        'gap_variation_deg': float(np.ptp(gaps, axis=1).max()),
        'gaps_deg': {k: gaps[:, j].round(3).tolist() for k, j in [('root', 0), ('tip', -1)]},
    }
    flags = [k for k in ('root_radius', 'pin_error', 'rigid_error', 'gap_variation_deg',
                         'shaft_deviation', 'shape_error')
             if result[k] > TAIL_LIMITS[k]]
    if fan:
        result['ledge_length'] = fan_ledge(xy.reshape(-1, 2), faces-faces.min(),
                                           np.max(abs(folded[:, :, 0])))
        if result['ledge_length'] > TAIL_LIMITS['ledge_length']:
            flags.append('ledge')

        def angles(paths):
            d = paths[:, -1] - paths[:, 0]
            return np.arctan2(d[:, 0], d[:, 1])

        yaw = angles(lines) - angles(neutral)
        # Each outer covert should travel with its own side of the fan.
        follow = min(yaw[names.index(group+str(i))]/yaw[ids[end]]
                     if abs(yaw[ids[end]]) > 1e-6 else 0.
                     for group in ('Upper', 'Under') for i, end in [(0, 0), (8, -1)])
        result['covert_follow'] = float(follow)
        if follow < TAIL_LIMITS['min_covert_follow']:
            flags.append('coverts')
    result['flags'] = flags
    return result, roots



def envelope_edges(shell, rest, w):
    """One continuous collar-to-rump contour with the cut ends excluded."""
    edges = np.unique(
        np.sort(np.vstack([shell[:, [i, (i + 1) % 3]] for i in range(3)]), axis=1), axis=0
    )
    body = np.zeros(len(rest), bool)
    body[shell[(w < 0.94) & (rest[shell, 2].mean(axis=1) > -0.43)]] = True
    return edges, body[edges].all(axis=1)


def outline_changes(points, rest, edges, eligible, matrix, height):
    """Compare with rest in the exact same camera and trunk frame."""
    contour = outline(points, edges, eligible, matrix, height)
    reference = outline(rest, edges, eligible, matrix, height)
    for flag in contour:
        centre = np.mean(flag['xy'], axis=0)
        flag['in_rest'] = any(
            f['kind'] == flag['kind']
            and np.linalg.norm(np.mean(f['xy'], axis=0) - centre) < 0.08 * height
            and f.get('fraction', 0) + 0.09 >= flag.get('fraction', 0)
            and f.get('angle', 0) + 8 >= flag.get('angle', 0)
            for f in reference
        )
    return contour


class Review:
    def __init__(self, topo, neutral, folder):
        self.bones = topo['bones']
        self.neutral = neutral
        self.joints, self.weights = [], []
        faces, source, owners = {}, [], []
        for name, g in topo['geometry'].items():
            joint = array(g['joints'], '<u2', 4)
            wt = array(g['weights'], cols=4)
            self.joints.append(joint)
            self.weights.append(wt)
            faces[name] = array(g['index'], '<u4').astype(int) + len(source)
            source.extend(g.get('source') or range(len(joint)))
            owners.extend(np.array(self.bones)[joint[np.arange(len(wt)), wt.argmax(axis=1)]])
        self.joints = np.vstack(self.joints)
        self.weights = np.vstack(self.weights)
        self.surfaces = list(faces)
        self.rest = rest = self.positions(neutral)
        self.cards, self.contact_cache = {}, {}
        body = faces['Plumage']
        shell = np.vstack((body, faces['FlankL'], faces['FlankR'], faces['Rump']))
        self.feathers = topo['geometry']['Rectrices']
        self.wings = np.vstack([faces['FlightsL'], faces['FlightsR']])
        self.source = np.array(source)
        w = array(topo['mantle'], cols=1).ravel()[self.source[shell]].mean(axis=1)
        z = rest[shell, 2].mean(axis=1)
        self.rump = faces['Rump']
        self.shell = shell
        self.height = np.ptp(rest[np.unique(shell[z > -0.43]), 1])
        parts = {
            'head': shell[w > 0.94],
            'neck': shell[(w > 0.5) & (w <= 0.94)],
            'trunk': shell[(w <= 0.5) & (z >= -0.46)],
            'rump': shell[z < -0.46],
            'tail': faces['Rectrices'],
        }
        legs = faces['Feet']
        self.probes = {}
        for sign, side in enumerate('LR', 1):
            self.cards[side] = np.unique(faces['Flights' + side]).reshape(
                topo['geometry']['Flights' + side]['grid']
            )
            parts['flights' + side] = faces['Flights' + side]
            parts['leg' + side] = legs[np.sign(rest[legs[:, 0], 0]) == (1 if side == 'L' else -1)]
            self.probes['flights' + side] = np.unique(faces['Flights' + side])
            # The proximal bones should be inside. Check them separately
            # for *exposure*, never penalize them for being buried.
            ids = np.unique(parts['leg' + side])
            self.probes['foot' + side] = np.array(
                [i for i in ids if owners[i].startswith(('Tarsus', 'Pad', 'Toe', 'Claw'))]
            )
        self.probes['head'] = np.unique(parts['head'])
        self.regions = {name: Region(f, rest, name.startswith('flights')) for name, f in parts.items()}
        self.reference = {k: g.measure(rest) for k, g in self.regions.items()}
        self.inv = np.linalg.pinv(self.vertex_frames(neutral))
        self.field = BodyField(
            folder, np.vstack([parts['trunk'], parts['neck']]), self.source, array(topo['sculpt'])
        )
        self.depth0 = self.clearance(rest, neutral)
        self.edges, self.eligible = envelope_edges(shell, rest, w)

    def positions(self, sample):
        return np.vstack([array(sample['vertices'][k]) for k in self.surfaces]).astype(float)

    def vertex_frames(self, sample):
        b = np.asarray(sample['transforms']).reshape(-1, 4, 4).transpose(0, 2, 1)[:, :3, :3]
        return np.einsum('ij,ijkl->ikl', self.weights, b[self.joints])

    def clearance(self, p, sample):
        groups = {name: p[ids] for name, ids in self.probes.items()}
        groups['bill'] = array(sample['bill'])
        groups['knee'] = np.array([sample['points']['Tibiotarsus' + s] for s in 'LR'])
        d = self.field.distances(p, np.vstack(list(groups.values())))
        return dict(zip(groups, np.split(d, np.cumsum([len(v) for v in groups.values()])[:-1])))

    def review(self, name, data):
        p = self.positions(data)
        transform = self.vertex_frames(data) @ self.inv
        stats, flags, markers = {}, [], []
        for label, part in self.regions.items():
            base, area0, vol0 = self.reference[label]
            normal, area, volume = part.measure(p)
            # Compare the oriented face with the transported neutral normal,
            # so turning a rigid part through 180 degrees is not a flip.
            f = part.f
            expected = sum(np.einsum('ijk,ik->ij', transform[f[:, i]], base) for i in range(3))
            if label.startswith('flights'):
                # A web curls around the ribs and uncurls into the fan. Compare
                # each rendered triangle to its own wider strip, transporting
                # the two material axes across several adjacent rows/columns.
                grid = self.cards[label[-1]]
                r, c = np.indices(grid.shape[1:])
                v = p[grid]
                across = v[:, r, (c + 2).clip(max=c.max())] - v[:, r, (c - 2).clip(min=0)]
                along = v[:, (r + 2).clip(max=r.max()), c] - v[:, (r - 2).clip(min=0), c]
                axis = np.cross(across, along).reshape(-1, 3)
                expected = axis[f - grid.min()].sum(axis=1) * (1 if label.endswith('L') else -1)
            valid = area0 > 1e-9
            flipped = ((normal * expected).sum(axis=1) < 0) & valid
            collapsed = (area < 0.02 * area0) & valid
            dv = None if vol0 is None else 100 * (volume / vol0 - 1)
            stats[label] = {
                'triangles': len(f),
                'inverted': int(flipped.sum()),
                'collapsed': int(collapsed.sum()),
                'excluded': int((~valid).sum()),
                'inverted_area_pct': round(100 * float(area0[flipped].sum() / area0.sum()), 4),
                'volume_change_pct': None if dv is None else round(dv, 3),
                'area_change_pct': round(float(100 * (area.sum() / area0.sum() - 1)), 3),
            }
            if flipped.any() or collapsed.any():
                flags.append('fold ' + label)
                marks = f[flipped | collapsed]
                markers.append(('fold', p[marks].mean(axis=1)))
            if dv is not None and abs(dv) > VOLUME:
                flags.append('volume ' + label)
                markers.append(('volume', p[np.unique(f)].mean(axis=0, keepdims=True)))

        # Cache only exact repeats of the local geometry. A head turn, puff
        # or change in the flight surfaces invalidates the corresponding test.
        wing_stats = {}
        for side in 'LR':
            grid = self.cards[side]
            faces = self.regions['flights' + side].f
            key = (side, hash(p[grid].tobytes()), hash(p[self.shell].tobytes()))
            if key not in self.contact_cache:
                self.contact_cache[key] = contacts(p, self.shell, faces, grid)
            c = wing_stats[side] = self.contact_cache[key]
            if c['body_crossings']:
                flags.append('wing/body ' + side)
                markers.append(('sdf', p[grid[c['body_cards'], 0, grid.shape[-1] // 2]]))
            if c['base_pairs']:
                flags.append('web/base ' + side)
                markers.append(('sdf', p[grid[np.unique(c['base_pairs']), 0, grid.shape[-1] // 2]]))

        feathers = self.regions['tail'].f
        key = ('tail', hash(p[feathers].tobytes()), hash(p[self.shell].tobytes()), hash(p[self.wings].tobytes()))
        if key not in self.contact_cache:
            self.contact_cache[key] = tail_contacts(p, self.shell, self.wings, feathers, self.feathers)
        tail_stats = self.contact_cache[key]
        fan_stats = None
        if name == 'rest' or name.startswith(('fan', 'flick')):
            fan_stats, roots = tail_checks(self.feathers, feathers, self.bones, self.neutral, data,
                                           name.startswith('fan'))
            fan_stats.update(attachment(p, roots, self.rump, self.wings, feathers, name == 'fan'))
            for k in ('root_body_gap', 'column_length'):
                if fan_stats[k] > TAIL_LIMITS[k]:
                    fan_stats['flags'].append(k)
            if name == 'rest' or name.startswith('fan'):
                join = fan_stats['join'] = tail_join(data['join'], roots)
                for k in ('brightness_step', 'edge_fraction'):
                    if join[k] > TAIL_LIMITS[k]:
                        fan_stats['flags'].append(k)
            flags.extend('tail ' + k for k in fan_stats['flags'])
            if fan_stats['flags']:
                markers.append(('limit', roots))
        for test in ('body_crossings', 'wing_crossings', 'feather_pairs'):
            if tail_stats[test]:
                flags.append('tail ' + test)
                markers.append(('sdf', np.array(tail_stats['locations'])))

        clearance = self.clearance(p, data)
        sdf = {}
        for k, d in clearance.items():
            if k == 'knee':
                sdf['knee_clearance'] = dict(zip('LR', d.round(5).tolist()))
                for side, depth in zip('LR', d):
                    if depth > 0:
                        flags.append('exposed knee ' + side)
                        markers.append(('sdf', np.array([data['points']['Tibiotarsus' + side]])))
                continue
            # A small amount of burial is present even in the closed pose.
            # Newly opened flight feathers have no exposed baseline.
            extra = np.maximum(0, -d)
            if not k.startswith('flights'):
                extra = np.maximum(0, extra - np.maximum(0, -self.depth0[k]))
            sdf[k] = {
                'max_depth': round(float(max(0, -d.min())), 5),
                'extra_depth': round(float(extra.max()), 5),
                'over_limit': int((extra > DEPTH).sum()),
            }
            if extra.max() > DEPTH:
                flags.append('contact ' + k)
                xyz = array(data['bill']) if k == 'bill' else p[self.probes[k]]
                markers.append(('sdf', xyz[extra > DEPTH]))

        joints = {}
        for bone, a in data['angles'].items():
            if 'Coverts' in bone:
                continue
            rule = next((k for k in LIMITS if bone.startswith(k)), None)
            if not rule:
                continue
            if bone == 'Skull':
                a = np.degrees(Rotation.from_quat(data['head']).magnitude())
            joints[bone] = round(float(a), 3)
            if a > LIMITS[rule] + 1e-4:
                flags.append('limit ' + bone)
                markers.append(('limit', np.array([data['points'][bone]])))

        views = {}
        images = []
        for view in CAMERAS:
            cam = data['views'][view]
            m = cam['clip']
            im = Image.open(io.BytesIO(base64.b64decode(cam['png']))).convert('RGBA')
            bg = Image.new('RGB', im.size, '#f2ede6')
            bg.paste(im, mask=im.getchannel('A'))
            draw = ImageDraw.Draw(bg)
            height = SIZE * self.height / data['span']
            contour = outline_changes(p, self.rest, self.edges, self.eligible, m, height)
            for flag in contour:
                if not flag['in_rest']:
                    xy = np.array(flag['xy'])
                    draw.line([tuple(pt) for pt in xy], fill=COLORS[flag['kind']], width=5)
                    flags.append(flag['kind'] + ' ' + view)
            for kind, points in markers:
                coords = project(points, m)
                for x, y in coords[:: max(1, len(coords) // 20)]:
                    if np.isfinite(x + y):
                        draw.ellipse((x - 3, y - 3, x + 3, y + 3), outline=COLORS[kind], width=2)
            views[view] = contour
            images.append(bg)
        result = {
            'flags': list(dict.fromkeys(flags)),
            'regions': stats,
            'silhouette': views,
            'sdf': sdf,
            'wing_contacts': wing_stats,
            'tail_contacts': tail_stats,
            'tail_motion': fan_stats,
            'angles_deg': joints,
            'inverted': sum(s['inverted'] for s in stats.values()),
            'collapsed': sum(s['collapsed'] for s in stats.values()),
            'neck_residual': data['neckResidual'],
            'blink': data['blink'],
            'loft': data['puff'],
            'rectrix_span': data['fanWidth'],
            'pin_error': data['pinError'],
            'claw_to_chin': data['clawGap'],
        }
        return result, images


COLORS = {
    'fold': '#df2546',
    'volume': '#8c46bc',
    'sdf': '#ed8225',
    'limit': '#338fc9',
    'flat': '#1cbb9a',
    'crease': '#f33894',
}


def font(n):
    for name in ('DejaVuSans.ttf', 'Arial.ttf'):
        try:
            return ImageFont.truetype(name, n)
        except OSError:
            pass
    return ImageFont.load_default()


def sheet(rows, path):
    width, height = 384, 300
    sheet = Image.new('RGB', (width * 3 + 40, 110 + height * len(rows)), '#fbf9f5')
    draw = ImageDraw.Draw(sheet)
    draw.text(
        (14, 8),
        'Mona    /    Rig review      •      Front    /    Left side    /    Back',
        font=font(25),
        fill='#34312f',
    )
    for i, (tag, color) in enumerate(COLORS.items()):
        x = 16 + i * 188
        draw.ellipse((x, 59, x + 13, 72), fill=color)
        draw.text((x + 20, 53), tag, font=font(18), fill='#34312f')
    for i, (name, report, views) in enumerate(rows):
        y = 94 + i * height
        title = LABELS.get(name, name.replace('_', ' ').title())
        issues = report['flags']
        label = f'{title}     |     {report["inverted"]} inverted     |     ' + (
            ', '.join(issues) or 'No flags'
        )
        draw.text((14, y), label, font=font(min(16, 1900 // max(1, len(label)))), fill='#423a37')
        for j, view in enumerate(views):
            sheet.paste(
                view.resize((width, width), Image.Resampling.LANCZOS).crop((0, 58, width, width - 58)),
                (10 + j * (width + 8), y + 24),
            )
    sheet.save(path)


def orientation_checks(strokes):
    """Check each contact, including where the other digits lie in projection."""
    rows = [s for s in strokes if s['samples']]
    if not rows:
        return {'flags': ['no contacts measured']}
    # Gaps and offsets are in GLB units. Allow several toe widths of
    # lateral freedom for the opposed toe, much less for a second rake.
    checks = {
        'max_gap': (max, 0.005),
        'nearest_margin': (min, 0.0),
        'pad_above_ankle': (min, 0.0),
        'tips_above_pad': (min, 0.0),
        'second_tip_gap': (max, 0.055),
        'hallux_offset': (max, 0.10),
    }
    worst, failed = {}, {}
    for k, (extreme, limit) in checks.items():
        worst[k] = extreme(s[k] for s in rows)
        failed[k] = [
            i
            for i, s in enumerate(strokes, 1)
            if s['samples'] and (s[k] <= limit if extreme is min else s[k] > limit)
        ]
    failed['missing_contact'] = [i for i, s in enumerate(strokes, 1) if not s['samples']]
    return {
        'worst': worst,
        'limits': {k: limit for k, (_, limit) in checks.items()},
        'failed_strokes': failed,
        'flags': [k for k, ids in failed.items() if ids],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--html', type=Path, default=HERE.parents[1] / 'index.html')
    parser.add_argument('--out', type=Path, default=HERE / 'out')
    parser.add_argument('--poses', nargs='+', choices=list(LABELS), help='Only these range poses, plus rest')
    parser.add_argument(
        '--scratch', action='store_true', help='Sample the scratch at 240 Hz using 60 Hz frame numbers'
    )
    parser.add_argument(
        '--frames', type=int, nargs='+', help='Scratch sample frames, numbered from the start of the motion'
    )
    args = parser.parse_args()
    if args.scratch and args.poses:
        parser.error('--scratch and --poses are separate reviews')
    if args.frames and (not args.scratch or min(args.frames) < 1 or max(args.frames) > 300):
        parser.error('--frames requires --scratch and frame numbers from 1 to 300')
    out = args.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    model = args.html.resolve().parent / 'model'
    src = still_pose(prep(args.html.read_text()))
    src = src.replace(
        'poseBill=makeMouth(billGeometry,', 'window.rigBill=billGeometry;poseBill=makeMouth(billGeometry,'
    )
    capture = (HERE / 'rig_capture.js').read_text()
    if args.scratch:
        capture = (HERE / 'digit_contact.js').read_text() + '\n' + capture
    src = src.replace('window.__cam=camera;', capture + '\nwindow.__cam=camera;')
    errors = []
    report = {
        'units': 'GLB units, degrees, volume and area relative to rest in percent',
        'method': {
            'frames': 'At 60 Hz after a two-second settle. Empty names only advance time.',
            'inverted': 'Face normal opposes the transported rest normal. Excludes degenerate rest faces.',
            'wing_contacts': 'Triangle crossings with the closed body and proximal quarter of other cards on each wing. Tangencies excluded.',
            'tail_contacts': 'Complete rectrix and covert shells against each other, both wings and the rump/body.',
            'web_orientation': 'Card triangle normal against local material axes spanning up to four rows and columns.',
            'collapsed': 'Less than 2% of neutral triangle area.',
            'volume': 'Closed with centroid caps at region boundaries. Open vanes have area only.',
            'silhouette': 'Body envelope projected without appendages. Only new or worsened runs flagged.',
            'sdf': 'Trunk field transported by nearest patch. Extra depth discounts rest contact.',
            'limits': 'Advisory excursions from bind. Skull orientation measured in the trunk frame.',
            'tail_motion': 'Posed shell vs bone at the feather socket, shaft gaps along the rachis, and outer covert yaw relative to outer rectrix. Ledges measured beyond folded width in the tail plane.',
            'shaft_deviation': 'Farthest 3D shaft midpoint from its root-tip line.',
            'shape_error': 'Maximum shell displacement vs Tail0 after rigid shaft alignment.',
            'root_body_gap': 'Distance to nearest posed rump triangle, maximum across all roots.',
            'columns': 'Parallel margins past wing tips in rear/top projections. Includes web in full fan.',
            'brightness_step': 'Peak mean luminance change across six rows in a 640 px rear close-up (0-255).',
            'edge_fraction': 'Peak fraction of the socket width with an edge of at least 3 luminance levels.',
            'rectrix_span': 'Lateral span across twelve posed shaft tips.',
            'pin_error': 'Largest standing digit endpoint displacement during a one-foot pose.',
        },
        'limits': {
            'angle_deg': LIMITS,
            'tail_motion': TAIL_LIMITS,
            'flat_length': FLAT_LENGTH,
            'flat_rms': FLAT_RMS,
            'crease_deg': CREASE,
            'extra_depth': DEPTH,
            'volume_pct': VOLUME,
        },
        'samples': {},
        'errors': errors,
    }
    rows = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(args=GL_ARGS)
        pg = browser.new_page(viewport={'width': SIZE, 'height': SIZE})
        pg.on('pageerror', lambda e: errors.append(str(e)))
        pg.on('console', lambda m: errors.append(m.text) if m.type == 'error' else None)
        pg.route(
            'http://mona.local/index.html*', lambda route: route.fulfill(body=src, content_type='text/html')
        )
        pg.route(
            'http://mona.local/model/*',
            lambda route: route.fulfill(path=model / route.request.url.split('/')[-1]),
        )
        pg.goto('http://mona.local/index.html?dev=1')
        pg.wait_for_function(
            '()=>window.rigTopology && window.rigPose && getComputedStyle(document.querySelector("#msg")).display==="none"'
        )
        pg.evaluate('(n)=>{__r.setPixelRatio(1); __r.setSize(n,n,false)}', SIZE)
        topo = pg.evaluate('rigTopology()')
        folds = [name for name in LABELS if name.startswith(('spread_', 'fan_'))]
        poses = args.poses or (topo['checks'] + folds)
        steps = [('', 0, 'rest')] + [(p, 66, p) for p in poses] + ([] if args.poses else MOTIONS)
        if args.scratch:
            report['method']['frames'] = (
                '240 Hz. Names give elapsed 60 Hz frame numbers after the button press.'
            )
            frames = sorted(set(args.frames or SCRATCH_FRAMES))
            steps = [('', 0, 'rest')]
            for prev, i in zip([0, *frames], frames):
                steps.append(('scratch' if not prev else '', 4 * (i - prev), f'scratch_{i:03}'))
        for action, ticks, name in steps:
            span = 3.87 if name.startswith('spread') else 3.2 if name.startswith('hop') else 2.63
            data = pg.evaluate('args=>rigSample(...args)', [action, ticks, SIZE if name else 0, span])
            if not name:
                continue
            if name == 'rest':
                checker = Review(topo, data, model)
            data['span'] = span
            result, images = checker.review(name, data)
            result['ticks'] = ticks
            report['samples'][name] = result
            rows.append((name, result, images))
            print(f'{name:16} {result["inverted"]:5}   ' + ', '.join(result['flags']), flush=True)
        if args.scratch:
            report['method']['scratch'] = (
                'Standing toe endpoints at every tick. Leading claw gap to the animated jaw '
                'landmark during the contact portion of each rake. Sweeps timed from button press. '
                'Nearest margin is the distance advantage of the closest forward claw over the other '
                'leg segments. The hallux offset uses the projection of the shank from the video angle.'
            )
            stats = pg.evaluate('window.scratchStats')
            intervals = np.diff([s['outward_s'] for s in stats['strokes']])
            stats.update(
                rate_hz=float(1 / intervals.mean()),
                interval_ms=float(1000 * intervals.mean()),
                interval_sd_ms=float(1000 * intervals.std()),
                measured_sweeps=sum(s['samples'] > 0 for s in stats['strokes']),
                max_landmark_gap=max(s['max_gap'] for s in stats['strokes']),
            )
            report['method']['solid'] = (
                'Both feet at every tick. Intersect the skinned pad, toe and claw triangles with '
                'the posed plumage, flank and rump mesh. Test containment of their vertices and '
                'all eight claw endpoints. Test both moving bill shells for crossings separately. '
                'Test digits against both skinned tarsal blades except the shared pad junction. '
                'Depth is the greatest interior probe distance to skin. '
                'Tangency and contact with loose feathers outside this solid are allowed.'
            )
            solid = stats['solid']
            solid['flags'] = []
            if (not solid['ticks'] or solid['ticks'] != stats['ticks']
                    or not solid.get('shaft_triangles') or 'shaft_crossings' not in solid):
                solid['flags'].append('incomplete digit check')
            if solid['failed_ticks'] or solid.get('shaft_crossings'):
                solid['flags'].append('digit penetration')
            print('Solid contact', solid['failed_ticks'], 'ticks, max depth', solid['max_depth'], solid['flags'])
            stats['foot'] = orientation_checks(stats['strokes'])
            print('Foot orientation', stats['foot'].get('worst'), stats['foot']['flags'])
            report['scratch'] = stats
        browser.close()
    report['schedule'] = steps
    base = 'rig-scratch' if args.scratch else 'rig'
    (out / f'{base}.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    sheet(rows, out / f'{base}.png')
    if not args.scratch:
        sheet(rows[: len(poses) + 1], out / 'rig-range.png')
    if not args.poses and not args.scratch:
        sheet(rows[len(poses) + 1 :], out / 'rig-motions.png')
    if errors:
        raise RuntimeError(errors)
    if args.scratch and report['scratch']['solid']['flags']:
        # A complete report with a failed hard gate is distinct from an
        # exception or an interrupted capture. The search can try another.
        raise SystemExit(3)


if __name__ == '__main__':
    main()

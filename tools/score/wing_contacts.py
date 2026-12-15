"""Double-sided triangle crossings on the actual feather cards and torso."""

import numpy as np
from scipy.spatial import cKDTree


def bounds(p):
    lo, hi = p.min(1), p.max(1)
    return (lo + hi) * 0.5, (hi - lo) * 0.5


def crossings(a, b, ignore=None):
    """Return triangle pairs crossing in 3D. Coplanar touches are not penetration.

    Use size bins for the broad phase. A single long triangle should not set
    the query radius for thousands of tiny ones near the tips of the vanes.
    """
    x, dx = bounds(a)
    y, dy = bounds(b)
    keep = ((y + dy >= (x - dx).min(0)) & (y - dy <= (x + dx).max(0))).all(1)
    result = []
    for low, high in zip([0, 0.009, 0.019, 0.036], [0.009, 0.019, 0.036, np.inf]):
        ids = np.where(keep & (dy.max(1) >= low) & (dy.max(1) < high))[0]
        if not len(ids):
            continue
        tree = cKDTree(y[ids])
        radius = dx.max(1) + dy[ids].max() + 1e-8
        for start in range(0, len(x), 4000):
            s = slice(start, start + 4000)
            lists = tree.query_ball_point(x[s], radius[s], p=np.inf)
            i = np.repeat(np.arange(len(lists)) + start, list(map(len, lists)))
            if not len(i):
                continue
            j = ids[np.concatenate(lists).astype(int)]
            mask = (abs(y[j] - x[i]) <= dx[i] + dy[j]).all(1)
            if ignore is not None:
                mask &= ~ignore(i, j)
            i, j = i[mask], j[mask]
            if not len(i):
                continue
            aa, bb = a[i], b[j]
            # Clip each triangle to the other's plane. The two segments
            # along the intersection line must have a non-zero overlap.
            na, nb = normal(aa), normal(bb)
            da = np.einsum('ijk,ik->ij', aa - bb[:, :1], nb)
            db = np.einsum('ijk,ik->ij', bb - aa[:, :1], na)
            cut = (da.min(1) < 0) & (da.max(1) > 0) & (db.min(1) < 0) & (db.max(1) > 0)
            if not cut.any():
                continue
            axis = np.cross(na[cut], nb[cut])
            axis /= np.maximum(1.0e-25, np.linalg.norm(axis, axis=1))[:, None]
            left, right = interval(aa[cut], da[cut], axis)
            u, v = interval(bb[cut], db[cut], axis)
            overlap = np.minimum(right, v) - np.maximum(left, u) > 1.0e-7
            if overlap.any():
                result.append(np.column_stack((i[cut][overlap], j[cut][overlap])))
    return np.concatenate(result) if result else np.empty((0, 2), int)


def normal(tri):
    return np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])


def interval(tri, d, axis):
    x = np.einsum('ijk,ik->ij', tri, axis)
    dn = np.roll(d, 1, axis=1)
    t = np.divide(d, d - dn, out=np.zeros_like(d), where=d != dn)
    p = x + t * (np.roll(x, 1, axis=1) - x)
    return np.where(d * dn <= 0, p, np.inf).min(1), np.where(d * dn <= 0, p, -np.inf).max(1)


def contacts(points, torso, faces, grid):
    """Check both surfaces of every vane. Also check every web against
    the proximal quarter of every other web, irrespective of row or side."""
    owner = (faces[:, 0] - grid.min()) // grid[0].size
    root = ((faces - grid.min()) % grid[0].size).min(1) < grid.shape[2] * ((grid.shape[1] - 1) // 4)
    cards = points[faces]
    skin = crossings(cards, points[torso])
    i, j = crossings(cards[root], cards, lambda i, j: owner[root][i] == owner[j]).T
    pairs = np.unique(np.sort(np.column_stack([owner[root][i], owner[j]]), axis=1), axis=0)
    return {
        'cards': len(grid),
        'body_crossings': len(skin),
        'body_cards': np.unique(owner[skin[:, 0]]).tolist(),
        'base_pairs': pairs.tolist(),
    }


def tail_contacts(points, torso, wings, faces, info):
    """Whole vane against whole vane, including the edges and undersides."""
    names = np.asarray(info['feathers'])
    owner = (faces[:, 0] - faces.min()) // info['stride']
    tail = points[faces]
    body = crossings(tail, points[torso])
    wing = crossings(tail, points[wings])
    i, j = crossings(tail, tail, lambda i, j: owner[i] >= owner[j]).T
    pairs = np.unique(np.column_stack([owner[i], owner[j]]), axis=0)
    ids = np.unique(np.r_[body[:, 0], wing[:, 0], i])
    return {
        'feathers': len(names),
        'body_crossings': len(body),
        'body_feathers': names[np.unique(owner[body[:, 0]])].tolist(),
        'wing_crossings': len(wing),
        'feather_pairs': names[pairs].tolist(),
        'locations': tail[ids[:32]].mean(1).round(5).tolist(),
    }

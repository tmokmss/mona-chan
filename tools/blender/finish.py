"""Bake the Blender sculpt into mona.glb, mona-sdf.bin and mona.json.

Blend visible reference views on the welded surface and shade the folded
wings using the sculpt's feather contours. Fit the eye rings, bill hinge,
leg roots and ankle offsets to the reference masks. The padded distance
grid lets the page plant feathers on the same surface.

Run python3 finish.py with trimesh, scipy, opencv and pillow.
"""
import json, sys
from pathlib import Path
import numpy as np, trimesh, cv2
from scipy import ndimage as ndi
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools/score")); sys.path.insert(0, str(HERE))
import score, profiles
from plumage import paint_wings, smooth

TEX, GRID, N = 2048, 0.025, 800


def view_frame(name):
    d, up = (np.array(a, float) for a in score.VIEWS[name]); return d, up, np.cross(up, d)

class View:
    """A reference view laid over the model's outline in that view, as score.py does."""
    def __init__(self, name, pts):
        self.name = name; self.d, self.up, self.right = view_frame(name)
        self.r = np.asarray(Image.open(ROOT / "tools/score/target" / f"{name}.png").convert("RGB")).astype(float)
        self.rm = score.ref_mask(self.r)
        fx, fy = pts @ self.right, pts @ self.up
        self.s = 0.8 * N / max(np.ptp(fx), np.ptp(fy)); self.c = ((fx.max() + fx.min()) / 2, (fy.max() + fy.min()) / 2)
        x, y, _ = self.project(pts)
        mm = np.zeros((N, N), bool); mm[np.clip(np.round(y).astype(int), 0, N - 1), np.clip(np.round(x).astype(int), 0, N - 1)] = True
        mm = ndi.binary_fill_holes(ndi.binary_closing(mm, iterations=3))
        _, _, body, beak = profiles.load(name)
        self.body = body                                            # the reference outline without legs and beak, to match the model's
        kr, km = score.scales(body, mm); self.xr, self.xm = score.place_xf(body, kr, 480), score.place_xf(mm, km, 480)
    def project(self, p):
        return (p @ self.right - self.c[0]) * self.s + N / 2, N / 2 - (p @ self.up - self.c[1]) * self.s, p @ self.d
    def to_ref(self, x, y):
        return score.from_canvas(self.xr, *score.to_canvas(self.xm, x, y))
    def from_ref(self, rx, ry):
        x, y = score.from_canvas(self.xm, *score.to_canvas(self.xr, rx, ry))
        return (x - N / 2) / self.s + self.c[0], (N / 2 - y) / self.s + self.c[1]

def reflectance(rgb, normal, view):
    """Estimate diffuse feather colour under the page's neutral studio."""
    s = rgb / 255
    rgb_lin = np.where(s > .04045, ((s+.055)/1.055)**2.4, s/12.92)
    aces_in = np.array([[.59719,.35458,.04823], [.076,.90834,.01566], [.0284,.13383,.83777]])
    aces_out = np.array([[1.60475,-.53108,-.07367], [-.10208,1.10813,-.00605], [-.00327,-.07276,1.07602]])
    fit = np.clip(rgb_lin @ np.linalg.inv(aces_out).T, 0, .982)
    a = 1-.983729*fit
    b = .0245786-.432951*fit
    c = .000090537+.238081*fit
    linear = .6*((np.sqrt(b*b+4*a*c)-b)/(2*a)) @ np.linalg.inv(aces_in).T
    nd = normal @ view
    wrap = np.maximum(0, (nd+.35)/1.35)
    hemi = .5+.5*normal[:,1:2]
    illumination = (.58*(np.array([.30,.25,.21])+hemi*np.array([.70,.70,.68]))
                    +.78*wrap[:,None]**2*np.array([1,.90,.8])
                    +.70*np.maximum(0,-nd[:,None]))
    rim = .068*(1-np.abs(nd))**3*(.6+.4*np.maximum(0,normal[:,1]))
    albedo = np.clip((linear-rim[:,None]*np.array([1,.95,.90])) /
                     np.maximum(.26,illumination), 0, 1)
    srgb = np.where(albedo > .0031308, 1.055*albedo**(1/2.4)-.055, 12.92*albedo)
    return 255*srgb


def project(pts, nrm, views):
    """The reference colour at each surface point: from the views that face it most squarely and see it (pink beak, legs and eye rings left out)."""
    acc = np.zeros((len(pts), 3)); wsum = np.zeros(len(pts))
    details = np.zeros(len(pts)); intrinsic = np.zeros_like(acc)
    for v in views:
        lab = score.lab(v.r); pink = (lab[..., 1] > 14) & v.rm
        sm = cv2.medianBlur(v.r.astype(np.uint8), 7).astype(float)
        ok = ndi.binary_erosion(v.rm, iterations=2) & ~ndi.binary_dilation(pink, iterations=3)
        ii = ndi.distance_transform_edt(~ok, return_distances=False, return_indices=True); rf = np.stack([sm[..., k][tuple(ii)] for k in range(3)], -1)
        x, y, z = v.project(pts)
        zb = np.full((N, N), -1e9); xi, yi = np.clip(np.round(x).astype(int), 0, N - 1), np.clip(np.round(y).astype(int), 0, N - 1)
        np.maximum.at(zb, (yi, xi), z); zb = ndi.maximum_filter(zb, 3)
        rx, ry = v.to_ref(x, y)

        # Use the position across a feathered section when the two
        # drawings differ slightly in width or belly curvature.
        # Do not stretch the tips of the head, tail or toes.
        def align(A, B, axis, a, b, ra, rb):
            ar = np.arange(A.shape[axis])
            br = np.arange(B.shape[axis])
            A = A if axis == 0 else A.T
            B = B if axis == 0 else B.T
            def spans(m, rows, at):
                has = m.any(1)
                lo = np.argmax(m, axis=1)
                hi = m.shape[1]-np.argmax(m[:,::-1], axis=1)-1
                return (np.interp(at, rows[has], lo[has]), np.interp(at, rows[has],hi[has]))
            lo, hi = spans(A, ar, a)
            rlo, rhi = spans(B, br, ra)
            frac = (b-lo)/np.maximum(1,hi-lo)
            warped = rlo+frac*(rhi-rlo)
            wt = smooth(38, 110, hi-lo)*smooth(22, 55, rhi-rlo)
            return rb + wt*.64*(warped-rb)
        _, _, body, _ = profiles.load(v.name)
        mm = ndi.binary_fill_holes(ndi.binary_closing(zb>-1e8, iterations=2))
        if v.name in ("left","right"):
            ry = align(mm, body, 1, x, y, rx, ry)
        else:
            rx = align(mm, body, 0, y, x, ry, rx)

        col = np.stack([ndi.map_coordinates(rf[..., k], [ry, rx], order=1, mode="nearest") for k in range(3)], -1)
        w = np.clip(nrm @ v.d, 0, 1) ** 8 * (z > zb[yi, xi] - 0.03)
        acc += w[:, None] * col; wsum += w
        intrinsic += w[:,None] * reflectance(col,nrm,v.d)
        # Mid-scale changes of value within the grey and ivory plumage.
        # Suppress the outline, pink areas and strong boundaries so a
        # projected colour break never produces a second edge.
        value = sm.mean(axis=-1)
        contrast = ndi.gaussian_filter(value, 1.8) - ndi.gaussian_filter(value, 6)
        inside = ndi.binary_erosion(ok, iterations=9)
        band = 11*np.tanh(contrast/11)*inside*smooth(42, 74, value)
        details += w*ndi.map_coordinates(band, [ry, rx], order=1, mode="nearest")
    denom = np.maximum(wsum, 1e-9)
    return acc / denom[:, None], details / denom, intrinsic / denom[:,None]

def texture(mesh, views):
    """Colour classes (black / grey / light) from the projected references, per vertex, smoothed over the surface so specks go and edges run smooth,
    then sharpened per texel and painted with flat palette colours."""
    uv = mesh.visual.uv; F = mesh.faces; V = mesh.vertices; Nv = mesh.vertex_normals
    key = np.round(V / 1e-5).astype(np.int64); _, uq, inv = np.unique(key, axis=0, return_index=True, return_inverse=True); inv = inv.ravel()
    U, Un = V[uq], Nv[uq]; Fu = inv[F]
    raw, details, intrinsic = project(U, Un, views)
    M = member(raw, U)
    _, ey, ez = EYES[0]
    k = (smooth(ez - 0.05, ez - 0.01, U[:, 2]) * smooth(ey - 0.07, ey - 0.03, U[:, 1]))[:, None]      # the black cap comes down over the forehead and lores to the beak
    M = M * (1 - k) + k * np.array([1.0, 0, 0, 0])
    k = (smooth(ez - 0.02, ez + 0.03, U[:, 2]) * smooth(0.36, 0.32, U[:, 1]) * smooth(0.2, 0.26, U[:, 1]))[:, None]      # white chin: the cheeks meet under the beak
    M = M * (1 - k) + k * np.array([0, 0, 0, 1.0])
    for e in EYES:                                   # the eye sits in the black of the cap: a black patch around it
        k = np.exp(-(np.linalg.norm(U - e, axis=1) / EYE_R) ** 4)[:, None]
        M = M * (1 - k) + k * np.array([1.0, 0, 0, 0])
    import scipy.sparse as sp
    e = np.concatenate([Fu[:, [0, 1]], Fu[:, [1, 2]], Fu[:, [2, 0]]]); e = np.concatenate([e, e[:, ::-1]])
    A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(U),) * 2).tocsr(); A.data[:] = 1
    A = sp.diags(1 / np.asarray(A.sum(1)).ravel()) @ A
    for _ in range(SMOOTH): M = 0.5 * M + 0.5 * (A @ M)
    M = islands(M, U, Fu)
    for _ in range(8): M = 0.5 * M + 0.5 * (A @ M)
    np.save(HERE / "raw.npy", np.concatenate([raw, U, M], 1).astype(np.float32))
    tid = np.full((TEX, TEX), -1, np.int32); P = np.stack([uv[:, 0], 1 - uv[:, 1]], -1) * TEX - 0.5   # image rows go down, uv v goes up
    for i, f in enumerate(F):
        cv2.fillConvexPoly(tid, np.round(P[f] * 16).astype(np.int32), int(i), lineType=cv2.LINE_8, shift=4)
    ty, tx = np.nonzero(tid >= 0); t = tid[ty, tx]; f = F[t]
    a, b, c = P[f[:, 0]], P[f[:, 1]], P[f[:, 2]]; q = np.stack([tx, ty], -1).astype(float)
    den = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1]); den = np.where(np.abs(den) < 1e-12, 1e-12, den)
    l1 = ((b[:, 1] - c[:, 1]) * (q[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (q[:, 1] - c[:, 1])) / den
    l2 = ((c[:, 1] - a[:, 1]) * (q[:, 0] - c[:, 0]) + (a[:, 0] - c[:, 0]) * (q[:, 1] - c[:, 1])) / den
    L = np.clip(np.stack([l1, l2, 1 - l1 - l2], -1), 0, 1); L /= L.sum(1, keepdims=True)
    pts = (V[f] * L[..., None]).sum(1); m = (M[inv[f]] * L[..., None]).sum(1)
    detail = (details[inv[f]] * L).sum(1)
    diffuse = (intrinsic[inv[f]] * L[...,None]).sum(1)
    img = np.zeros((TEX, TEX, 3)); have = np.zeros((TEX, TEX), bool)
    for start in range(0, len(pts), 100000):
        chunk = slice(start, start+100000)
        colour = paint_wings(pts[chunk], paint(m[chunk], pts[chunk]))
        x, y, z = pts[chunk].T
        albedo = diffuse[chunk]
        # Preserve the baked feather contour around the pale tips.
        # Fit continuous shades of grey on the breast and the mantle.
        coverage = (smooth(.17,.58,z)*smooth(.36,.22,y)*.91 +
                    smooth(.37,.12,z)*smooth(-.59,-.35,z)*smooth(-.33,-.14,y)*.27)
        coverage *= smooth(12,35,albedo.mean(1))
        colour += coverage[:,None] * np.clip(albedo-colour, -61, 58)
        value = detail[chunk] * smooth(-.59, -.35, z) * .72
        img[ty[chunk], tx[chunk]] = colour + value[:, None]
    have[ty, tx] = True
    ii = ndi.distance_transform_edt(~have, return_distances=False, return_indices=True)
    return np.stack([img[..., k][tuple(ii)] for k in range(3)], -1)

# flat colour regions: black / dark grey / grey / light; light is white on the head and wing patch, cream on the belly.
# Between the coarse classes (black, the greys, light) the edge is crisp; the two greys blend smoothly (the breast and flanks a little darker than the back)
PAL = {"black": (34, 33, 35), "dgrey": (96, 99, 106), "grey": (128, 132, 140), "white": (246, 245, 243), "cream": (234, 226, 214)}
EDGES = (29.0, 47.0, 62.0)      # L* between black | dark grey | grey | light
SMOOTH, SHARP, MINC = 25, 14.0, 500
EYE_R = 0.085
SOFT_GL = 2.5
EYES = []

def member(raw, pts):
    L = score.lab(raw)[:, 0]
    s = lambda e, w=2.0: 1 / (1 + np.exp(-(L - e) / w))
    a, g, b = s(EDGES[0]), s(EDGES[1], 4.0), s(EDGES[2])
    return np.stack([1 - a, a * (1 - b) * (1 - g), a * (1 - b) * g, a * b], -1)

def islands(M, U, Fu):
    """Small islands of a coarse class (black, grey, light) take the class around them; of the light islands on the upper body only the largest
    (the wing patch) stays."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    C = np.stack([M[:, 0], M[:, 1] + M[:, 2], M[:, 3]], -1); lab = C.argmax(1)
    e = np.concatenate([Fu[:, [0, 1]], Fu[:, [1, 2]], Fu[:, [2, 0]]])
    kill = np.zeros(len(U), bool); patch = []
    for k in range(3):
        ee = e[(lab[e[:, 0]] == k) & (lab[e[:, 1]] == k)]
        _, cc = connected_components(sp.coo_matrix((np.ones(len(ee)), (ee[:, 0], ee[:, 1])), shape=(len(U),) * 2), directed=False)
        for c in np.unique(cc[lab == k]):
            idx = (cc == c) & (lab == k)
            if idx.sum() >= MINC: continue
            if k == 2 and U[idx, 1].mean() > -0.2 and U[idx, 2].mean() < 0.4: patch.append(idx)
            kill |= idx
    if patch: kill &= ~max(patch, key=lambda i: i.sum())
    cols = [[0], [1, 2], [3]]
    for k in range(3):
        idx = kill & (lab == k); M[np.ix_(idx, cols[k])] = 0
    M[kill] /= np.maximum(M[kill].sum(1, keepdims=True), 1e-9)
    bad = kill & (M.sum(1) < 0.5); M[bad] = [0, 0, 1, 0]
    return M

def paint(m, pts):
    c = np.stack([m[:, 0], m[:, 1] + m[:, 2], m[:, 3]], -1)
    w = np.exp(SHARP * (c - c.max(1, keepdims=True))); w /= w.sum(1, keepdims=True)
    gl = w[:, 1] + w[:, 2]; tl = c[:, 2] / np.maximum(c[:, 1] + c[:, 2], 1e-6)           # grey to light (breast to belly) blends over a wider band
    tl = np.clip((tl - 0.5) * SOFT_GL + 0.5, 0, 1); w[:, 1], w[:, 2] = gl * (1 - tl), gl * tl
    t = (m[:, 2] / np.maximum(m[:, 1] + m[:, 2], 1e-6))[:, None]
    grey = np.array(PAL["dgrey"]) * (1 - t) + np.array(PAL["grey"]) * t
    light = np.array(PAL["cream"]) + (np.array(PAL["white"]) - np.array(PAL["cream"])) * np.clip(pts[:, 1:2] / 0.3, 0, 1)
    return w[:, :1] * PAL["black"] + w[:, 1:2] * grey + w[:, 2:3] * light

def landmarks(mesh, views):
    out = {}
    for name in ("left", "right"):
        v = views[name]; lab = score.lab(v.r)
        # Use the pink ring as the landmark. The black cap joins the pupil in the side views.
        _, m, body, beak = profiles.load(name)
        bys, bxs = np.nonzero(beak); bx = bxs.max() if name == "left" else bxs.min(); by = bys.mean()
        dx = 1 if name == "left" else -1
        yy, xx = np.mgrid[0:v.r.shape[0], 0:v.r.shape[1]]
        win = (np.abs(yy - (by - 15)) < 25) & (dx * (xx - bx) > 2) & (dx * (xx - bx) < 50) & (lab[..., 1] > 11)
        ex, ey = xx[win].mean(), yy[win].mean()
        wx, wy = v.from_ref(ex, ey); o = v.right * wx + v.up * wy + v.d * 10
        hit, _, _ = mesh.ray.intersects_location([o], [-v.d], multiple_hits=False)
        out["eye" + ("L" if name == "left" else "R")] = hit[0].round(4).tolist()
        # beak base (where it meets the feathers) and tip, in this side view
        cols = np.nonzero(beak.any(0))[0]; tipx = cols.min() if name == "left" else cols.max(); basex = bx
        tipy = np.nonzero(beak[:, tipx])[0].mean(); near = beak & (dx * (xx - basex) > -16); b0 = np.array([yy[near].min(), yy[near].max()])   # the last 16 columns before the feathers
        (tz, tyw), (bz, byw) = [(lambda w: (w[0], w[1]))(v.from_ref(px, py)) for px, py in ((tipx, tipy), (basex - dx * 8, b0.mean()))]
        # from_ref gives (right, up) coordinates; in the side views right is -z (left view) or +z (right view)
        sz = -1 if name == "left" else 1
        h = abs(v.from_ref(basex - dx * 8, b0.max())[1] - v.from_ref(basex - dx * 8, b0.min())[1])
        out.setdefault("beak", []).append({"tip": [tyw, sz * tz], "base": [byw, sz * bz], "height": float(h)})
    out["beak"] = {k: np.mean([b[k] for b in out["beak"]], 0).round(4).tolist() for k in ("tip", "base", "height")}
    # Seat the bill at the width of its hinge on the rounded forehead.
    # Preserve the measured bill length even where the two side views
    # disagree about how deeply its base lies inside the cheek.
    bill = out["beak"]
    y, z = bill["base"]
    hinge = bill["height"] * .40
    hit, _, _ = mesh.ray.intersects_location([[hinge, y, 2]], [[0, 0, -1]], multiple_hits=False)
    bill["base"][1] = round(float(hit[0, 2]), 4)
    bill["tip"][1] = round(bill["tip"][1]+bill["base"][1]-z, 4)
    # Trace the centre of each tarsus. The toes fan out in roughly
    # the last third of the pink silhouette, so stop just above them.
    # Regress the centre line rather than trusting a single pink row.
    def tarsus(name):
        _, mask, _, _ = profiles.load(name)
        ys, xs = np.nonzero(profiles.load.legs)
        top = ys.min()
        stop = round(.62*np.ptp(ys))
        rows = np.unique(ys[ys < top + stop])
        if name in ("front", "back"):
            xs = abs(xs-np.nonzero(mask.any(0))[0].mean())
        centres = [np.median(xs[ys == row]) for row in rows]
        foot = np.polyval(np.polyfit(rows-top, centres, 1), [0, stop])
        view = views[name]
        if name in ("front", "back"):
            return (view.from_ref(foot[1], top)[0] - view.from_ref(foot[0], top)[0])
        sign = -1 if name == "left" else 1
        z0, y0 = view.from_ref(foot[0], top)
        z1, y1 = view.from_ref(foot[1], top+stop)
        return sign*z0, sign*z1, y0-y1

    lz, ankle_z, drop = np.mean([tarsus(name) for name in ("left", "right")], axis=0)
    spread = np.mean([tarsus(name) for name in ("front", "back")])
    out["ankleOffset"] = np.round([spread, -drop, ankle_z-lz], 4).tolist()
    v = views["front"]
    _, m, _, _ = profiles.load("front")
    ys, xs = np.nonzero(profiles.load.legs)
    top = ys.min()
    cx = np.nonzero(m.any(0))[0].mean()
    xl = np.abs(xs[ys < top + 12] - cx).mean()
    lx = abs(v.from_ref(cx + xl, top)[0] - v.from_ref(cx, top)[0])
    roots = []
    for sx in (-lx, lx):
        hit, _, _ = mesh.ray.intersects_location([[sx, -5, lz]], [[0, 1, 0]], multiple_hits=False)
        roots.append(hit[0].round(4).tolist())
    out["legRoots"] = roots
    return out

def main():
    # Loading as a concatenated mesh recomputes normals on either side
    # of the UV seam. Preserve Blender's continuous, smooth normals.
    scene = trimesh.load_scene(HERE / "body.glb", process=False)
    mesh, = scene.geometry.values()
    pts = mesh.sample(400000, seed=20261210)
    views = {n: View(n, pts) for n in score.VIEWS}
    lm = landmarks(mesh, views)
    ex, ey, ez = (abs(lm["eyeL"][0]) + abs(lm["eyeR"][0])) / 2, (lm["eyeL"][1] + lm["eyeR"][1]) / 2, (lm["eyeL"][2] + lm["eyeR"][2]) / 2
    EYES[:] = [np.array([ex, ey, ez]), np.array([-ex, ey, ez])]
    img = texture(mesh, views.values())
    (ROOT / "model").mkdir(exist_ok=True)
    tex = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)); tex.save(HERE / "tex.png")
    out = trimesh.Trimesh(mesh.vertices, mesh.faces, vertex_normals=mesh.vertex_normals, process=False)
    out.visual = trimesh.visual.TextureVisuals(uv=mesh.visual.uv, material=trimesh.visual.material.PBRMaterial(baseColorTexture=tex, roughnessFactor=1.0, metallicFactor=0.0))
    out.export(ROOT / "model/mona.glb")
    # distance grid (page units), positive outside: from a fine voxel fill of the surface
    # Measure to the surface voxels, including those at grid extrema.
    # Measuring to empty cells in a tight crop pushes crown and shoulder
    # feather roots out beyond the skin.
    pitch = 0.008
    vg = mesh.voxelized(pitch)
    surface = vg.matrix.copy()
    inside = ndi.binary_fill_holes(surface)
    margin = 38
    sd = ndi.distance_transform_edt(~np.pad(surface, margin)) * pitch
    sd[np.pad(inside, margin)] *= -1
    lo = vg.transform[:3, 3] - margin*pitch
    n = np.ceil((np.array(sd.shape)-1)*pitch/GRID).astype(int) + 1
    g = np.indices(n, dtype=float) * (GRID/pitch)
    d = ndi.map_coordinates(sd, g, order=1, mode="nearest")
    (ROOT / "model/mona-sdf.bin").write_bytes(np.ascontiguousarray(np.clip(np.round(d / 0.004), -127, 127).astype(np.int8).transpose(2, 1, 0)).tobytes())
    lm = {"sdf": {"origin": lo.round(5).tolist(), "step": GRID, "size": n.tolist(), "unit": 0.004}, **lm}
    (ROOT / "model/mona.json").write_text(json.dumps(lm, indent=1))
    print(json.dumps({k: v for k, v in lm.items() if k != "sdf"}))

if __name__ == "__main__":
    main()

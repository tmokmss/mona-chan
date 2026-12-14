"""Bake the Blender sculpt into mona.glb, mona-sdf.bin and mona.json.

Blend the six body views on the welded surface, project the native
face close-ups per texel across the head and shade the folded
wings using the sculpt's feather contours. Fit the eye rings, bill hinge,
leg roots and ankle offsets to the reference masks. The padded distance
grid lets the page plant feathers on the same surface.

Run python3 finish.py with trimesh, scipy, opencv and pillow.
Use --texture-only to update the existing GLB without a new sculpt.
"""
import io
import argparse
import json, sys
from pathlib import Path
import numpy as np, trimesh, cv2
from scipy import ndimage as ndi
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools/score")); sys.path.insert(0, str(HERE))
import score, face, profiles, rig
from plumage import paint_wings, smooth

TEX, GRID, N = 3072, 0.025, 800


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
        # Keep landmark and body registration independent of the judge resolution.
        canvas = 480
        kr, km = score.scales(body, mm, canvas)
        self.xr = score.place_xf(body, kr, canvas)
        self.xm = score.place_xf(mm, km, canvas)
    def project(self, p):
        return (p @ self.right - self.c[0]) * self.s + N / 2, N / 2 - (p @ self.up - self.c[1]) * self.s, p @ self.d
    def to_ref(self, x, y):
        return score.from_canvas(self.xr, *score.to_canvas(self.xm, x, y))
    def from_ref(self, rx, ry):
        x, y = score.from_canvas(self.xm, *score.to_canvas(self.xr, rx, ry))
        return (x - N / 2) / self.s + self.c[0], (N / 2 - y) / self.s + self.c[1]

def project(pts, nrm, views):
    """The reference colour at each surface point: from the views that face it most squarely and see it (pink beak, legs and eye rings left out)."""
    acc = np.zeros((len(pts), 3)); wsum = np.zeros(len(pts))
    details = np.zeros(len(pts))
    for v in views:
        lab = score.lab(v.r); pink = (lab[..., 1] > 14) & v.rm
        sm = cv2.medianBlur(v.r.astype(np.uint8), 7).astype(float)
        ok = ndi.binary_erosion(v.rm, iterations=2) & ~ndi.binary_dilation(pink, iterations=3)
        ii = ndi.distance_transform_edt(~ok, return_distances=False, return_indices=True); rf = np.stack([sm[..., k][tuple(ii)] for k in range(3)], -1)
        x, y, z = v.project(pts)
        zb = np.full((N, N), -1e9); xi, yi = np.clip(np.round(x).astype(int), 0, N - 1), np.clip(np.round(y).astype(int), 0, N - 1)
        np.maximum.at(zb, (yi, xi), z); zb = ndi.maximum_filter(zb, 3)
        rx, ry = v.to_ref(x, y)
        col = np.stack([ndi.map_coordinates(rf[..., k], [ry, rx], order=1, mode="nearest") for k in range(3)], -1)
        w = np.clip(nrm @ v.d, 0, 1) ** 8 * (z > zb[yi, xi] - 0.03)
        acc += w[:, None] * col; wsum += w
        # Mid-scale changes of value within the grey and ivory plumage.
        # Suppress the outline, pink areas and strong boundaries so a
        # projected colour break never produces a second edge.
        value = sm.mean(axis=-1)
        contrast = ndi.gaussian_filter(value, 1.8) - ndi.gaussian_filter(value, 6)
        inside = ndi.binary_erosion(ok, iterations=9)
        band = 11*np.tanh(contrast/11)*inside*smooth(42, 74, value)
        details += w*ndi.map_coordinates(band, [ry, rx], order=1, mode="nearest")
    denom = np.maximum(wsum, 1e-9)
    return acc / denom[:, None], details / denom

class FacePaint:
    """Project the face close-ups onto the uninflated head, before shell lighting.

    The drawings differ in scale and crown height. Register at the eye
    centres and fit crown and throat separately (pixels per body unit).
    """
    # Ring x, y, horizontal scale towards the nape, crown and cheek
    # scales and the rise of the upper cheek towards the back (px).
    PROFILES = {"left": (415, 315, 932, 815, 975, 25),
                "right": (549, 252, 819, 655, 871, 39)}

    def __init__(self):
        self.sources = {}
        for name in ("front", "left", "right", "top"):
            rgb = np.asarray(Image.open(score.HERE / "target" / f"face-{name}.png").convert("RGB"), float)
            # Only borrow plumage. Fill the interiors of the pink eye
            # rings too, including the dark pupils and catchlights.
            mask = score.ref_mask(rgb)
            pink = (rgb[..., 0] - rgb[..., 1] > 28) & mask
            pink = ndi.binary_fill_holes(ndi.binary_closing(pink, iterations=5))
            # Do not stretch the white background into the nape where
            # the profile turns away. Ease to black above the cheek.
            row = np.arange(len(rgb))[:, None]
            # The overhead view contains only the dark cap at its edges.
            if name == "top":
                eye_y = len(rgb)
            elif name == "front":
                eye_y = 284
            else:
                eye_y = self.PROFILES[name][1]
            undercoat = 30 + 92*smooth(eye_y+25, eye_y+96, row)
            inside = smooth(4, 20, ndi.distance_transform_edt(mask))
            value = undercoat + (rgb.mean(axis=2)-undercoat)*inside
            # The exposed feather line and the procedural bill and eyes
            # do not coincide exactly. Extend the surrounding plumage a
            # few pixels under the join without sampling the pink edges.
            ok = smooth(3, 7, ndi.distance_transform_edt(~pink))
            fill = 29 + 168*smooth(eye_y+71, eye_y+122, row)
            blur = cv2.GaussianBlur(value*ok, (0, 0), 9)
            margin = (blur + .002*fill)/(cv2.GaussianBlur(ok, (0, 0), 9) + .002)
            self.sources[name] = margin + (value-margin)*ok

    def sample(self, name, u, v):
        return ndi.map_coordinates(self.sources[name], [v, u], order=1, mode="nearest")

    def __call__(self, pts, colour):
        # The six-view cheek ends further back than the close-ups.
        # Pass through the grey of the mantle to avoid a second edge.
        x, y, z = pts.T
        weight = smooth(.392, .489, z)*smooth(.135, .225, y)
        keep = weight > 0
        if not keep.any():
            return colour
        x, y, z = pts[keep].T
        # Centre of the visible rings on the skull, in the sculpt's frame.
        dy, dz = y-.477, z-.844
        profile = np.empty_like(x)
        for name, sign in (("left", 1), ("right", -1)):
            u, v, sx, above, below, rise = self.PROFILES[name]
            use = (x >= 0) if sign == 1 else (x < 0)
            sy = below + (above-below)*smooth(-.04, .04, dy[use])
            # The reference on the right shows a longer cheek sweeping
            # up into a lower crown. Keep the same fit at the bill.
            back = smooth(.835, .61, z[use])
            sx = 1000 + (sx-1000)*smooth(.845, .706, z[use])
            v += rise*back*smooth(.327, .45, y[use])*smooth(.587, .495, y[use])
            profile[use] = self.sample(name, u-sign*dz[use]*sx, v-dy[use]*sy)

        # Screen up tilts towards the bill in the low frontal view.
        a = np.deg2rad(face.BELOW["front"])
        height = np.cos(a)*dy + np.sin(a)*dz
        v = 284-1430*height
        front = self.sample("front", 510+1370*x, v)
        # The bill hides different amounts of cheek in the three drawings.
        # Use the front of the chin across the join below the lores.
        # Hand over to the profiles before the front projection folds
        # back on itself at the crown. Keep one source across the midline.
        brow = smooth(.47, .565, y)
        width = .127 - .026*brow + .047*smooth(.395, .328, y)
        frontal = (1-smooth(width, width+.060, abs(x))) * smooth(.73, .867, z)
        profile = profile + (29-profile)*(1-smooth(.054, .135, abs(x)))*brow
        value = profile + (front-profile)*frontal

        # Look down onto the crown. The bill seam reaches farther back
        # in the drawing, especially at the central point. Ease that
        # correction away towards the nape and either side of the bill.
        u = 512 - 1610*x
        v = 512 - 1620*(z-.855)
        v += 48*smooth(.085, 0, abs(x))*smooth(.805, .923, z)
        # Hand off to the side views above the temples. The white
        # streaks seen from overhead stop short of the right eye.
        cap = smooth(.546, .582, y)*smooth(.61, .72, z)
        cap *= smooth(.175, .106, abs(x))
        if cap.any():
            use = cap > 0
            value[use] += cap[use]*(self.sample("top", u[use], v[use])-value[use])

        # Neutralise the light in the drawings and put the markings in
        # the same cool black, grey and warm ivory as the rest of the coat.
        tone = np.interp(value, [0, 28, 92, 133, 213, 240, 255],
                         [28, 35, 79, 121, 236, 247, 248])
        # The drawings already shade the overhang of the cheeks. Lift
        # the shadow before the page relights it, retaining fine tips.
        jaw = smooth(.414, .329, y)*smooth(.105, .195, abs(x))
        tone += .49*jaw*np.maximum(119-tone, 0)
        # Pale chin down sits in the shadow of the lower jaw.
        chin = smooth(.386, .302, y)*smooth(.207, .262, y)*smooth(.824, .938, z)
        tone -= 24*chin*smooth(115, 211, tone)
        pigment = tone[:, None] + [1, 0, 3] + smooth(130, 215, value)[:, None]*[2, 0, -8]
        # Taper the cap into the nape above the rear tips of the cheeks.
        nape = .485 + .046*smooth(.400, .515, y) + .013*smooth(.07, .18, abs(x))
        mantle = np.array([118, 119, 123])
        pigment = mantle + (pigment-mantle)*smooth(nape-.044, nape+.036, z)[:, None]
        colour[keep] += (pigment-colour[keep])*weight[keep, None]
        return colour


def texture(mesh, views):
    """Colour classes (black / grey / light) from the projected references, per vertex, smoothed over the surface so specks go and edges run smooth,
    then sharpened per texel and painted with flat palette colours."""
    uv = mesh.visual.uv; F = mesh.faces; V = mesh.vertices; Nv = mesh.vertex_normals
    key = np.round(V / 1e-5).astype(np.int64); _, uq, inv = np.unique(key, axis=0, return_index=True, return_inverse=True); inv = inv.ravel()
    U, Un = V[uq], Nv[uq]; Fu = inv[F]
    raw, details = project(U, Un, views)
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
    paint_face = FacePaint()
    img = np.zeros((TEX, TEX, 3), np.uint8)
    # Bound memory at higher atlas resolutions. Only materialise the
    # triangles, barycentric coordinates and colours for one strip.
    for start in range(0, TEX, 64):
        ty, tx = np.nonzero(tid[start:start+64] >= 0)
        ty += start
        f = F[tid[ty, tx]]
        a, b, c = P[f[:, 0]], P[f[:, 1]], P[f[:, 2]]; q = np.stack([tx, ty], -1).astype(float)
        den = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1]); den = np.where(np.abs(den) < 1e-12, 1e-12, den)
        l1 = ((b[:, 1] - c[:, 1]) * (q[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (q[:, 1] - c[:, 1])) / den
        l2 = ((c[:, 1] - a[:, 1]) * (q[:, 0] - c[:, 0]) + (a[:, 0] - c[:, 0]) * (q[:, 1] - c[:, 1])) / den
        L = np.clip(np.stack([l1, l2, 1 - l1 - l2], -1), 0, 1); L /= L.sum(1, keepdims=True)
        pts = (V[f] * L[..., None]).sum(1); m = (M[inv[f]] * L[..., None]).sum(1)
        detail = (details[inv[f]] * L).sum(1)
        colour = paint_wings(pts, paint(m, pts))
        value = detail * smooth(-.59, -.35, pts[:, 2])
        img[ty, tx] = np.clip(paint_face(pts, colour + value[:, None]), 0, 255)
    ii = ndi.distance_transform_edt(tid < 0, return_distances=False, return_indices=True)
    return img[tuple(ii)]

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

def main(keep_attachments=False, texture_only=False):
    # Loading as a concatenated mesh recomputes normals on either side
    # of the UV seam. Preserve Blender's continuous, smooth normals.
    model = ROOT / "model/mona.glb"
    source = io.BytesIO(rig.sculpt(model.read_bytes())) if texture_only else HERE / 'body.glb'
    scene = trimesh.load_scene(source, file_type='glb', process=False)
    mesh, = scene.geometry.values()
    pts = mesh.sample(400000, seed=20261210)
    views = {n: View(n, pts) for n in score.VIEWS}
    lm = json.loads((ROOT / "model/mona.json").read_text()) if texture_only else landmarks(mesh, views)
    ex, ey, ez = (abs(lm["eyeL"][0]) + abs(lm["eyeR"][0])) / 2, (lm["eyeL"][1] + lm["eyeR"][1]) / 2, (lm["eyeL"][2] + lm["eyeR"][2]) / 2
    EYES[:] = [np.array([ex, ey, ez]), np.array([-ex, ey, ez])]
    img = texture(mesh, views.values())
    (ROOT / "model").mkdir(exist_ok=True)
    tex = Image.fromarray(img)
    out = trimesh.Trimesh(mesh.vertices, mesh.faces, vertex_normals=mesh.vertex_normals, process=False)
    out.visual = trimesh.visual.TextureVisuals(uv=mesh.visual.uv, material=trimesh.visual.material.PBRMaterial(baseColorTexture=tex, roughnessFactor=1.0, metallicFactor=0.0))
    # Existing normals have already been normalised. Repeating that on
    # each texture pass can drift by a float32 rounding step.
    sculpt = out.export(file_type='glb', unitize_normals=not texture_only)
    if texture_only:
        model.write_bytes(rig.bind(sculpt, lm))
        return
    tex.save(HERE / "tex.png")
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
    metadata = ROOT / "model/mona.json"
    if keep_attachments:
        previous = json.loads(metadata.read_text())
        lm = {key: previous[key] for key in lm}
    lm = {"sdf": {"origin": lo.round(5).tolist(), "step": GRID, "size": n.tolist(), "unit": 0.004}, **lm}
    model.write_bytes(rig.bind(sculpt, lm))
    metadata.write_text(json.dumps(lm, indent=1))
    print(json.dumps({k: v for k, v in lm.items() if k != "sdf"}))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keep-attachments", action="store_true",
                        help="reuse the page's bill, eye and leg landmarks")
    parser.add_argument("--texture-only", action="store_true",
                        help="rebake on the existing mona.glb mesh, preserving its UVs, grid and attachments")
    main(**vars(parser.parse_args()))

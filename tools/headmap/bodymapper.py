"""Projects the photos onto a 2-degree map of the body (directions from the body origin), like mapper.py does for the head.
Per photo: fit a scaled-orthographic view to the landmarks, warp toward the body outline points, and sample the brightness of every texel
that faces the camera, normalised so the black cap is 0 and the white cheek is 1 (black/white sample points in bodyphotos.json).
Writes bodymap.png (R = brightness, G = confidence) and bdbg_<photo>.png (the body grid drawn on each photo)."""
import json, numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot
from scipy import ndimage as ndi
from PIL import Image, ImageDraw
from mapper_common import look, view, tps_fit, tps_apply
L = {k: np.array([v["x"], v["y"], v["z"]]) if isinstance(v, dict) else v for k, v in json.load(open("landmarks3d.json")).items()}
S = np.load("bodysurf.npy"); MH, MW = S.shape[:2]; Q = S[..., :3].reshape(-1, 3); N = S[..., 3:6].reshape(-1, 3); HW = S[..., 6].reshape(-1)
O = np.zeros(3)
acc_l = np.zeros(len(Q)); acc_w = np.zeros(len(Q))
for name, ph in json.load(open("bodyphotos.json")).items():
    im = np.asarray(Image.open(ph["file"]).convert("RGB")).astype(float); H, W = im.shape[:2]; lum = ndi.gaussian_filter(im @ [0.3, 0.59, 0.11] / 255, 1.0)
    feat = list(ph["pts"]); X = np.array([L[k] for k in feat]).reshape(-1, 3); uv = np.array([ph["pts"][k] for k in feat], float).reshape(-1, 2)   # close-ups list no landmarks: their head is out of scale with the body
    g = ph["guess"]; O2 = np.array(ph["outline"], float)
    def proj(z, P_): R = view(*z[:3]); return z[3] * (R @ P_.T).T[:, :2] + z[4:6]
    s0 = np.ptp(O2, 0).max() / 2.6; R0 = view(g[0], g[1], 0)
    z = np.concatenate([g[:2], [0, s0], O2.mean(0) - s0 * (R0 @ Q[HW < 0.5].T).T[:, :2].mean(0)])
    for it in range(15):   # match outline points to the nearest silhouette point, refit, repeat
        R = view(*z[:3]); facing = N @ (-R[2]); sil = np.where((np.abs(facing) < 0.15) & (HW < 0.5))[0]; s2 = proj(z, Q[sil])
        match = Q[sil[[np.argmin(((s2 - o) ** 2).sum(1)) for o in O2]]]
        def res(zz): return np.concatenate([(proj(zz, X) - uv).ravel(), (proj(zz, match) - O2).ravel(), 2.0 * (np.array(zz[:2]) - g[:2])])
        z = least_squares(res, z).x
    R = view(*z[:3]); q2 = proj(z, Q); facing = N @ (-R[2]); sil = (np.abs(facing) < 0.15) & (HW < 0.5); s2 = q2[sil]
    print(name, "view az %.0f el %.0f roll %.0f, landmark err %.1f, outline err %.1f" % (z[0], z[1], z[2], np.abs(proj(z, X) - uv).max(initial=0), np.abs(proj(z, match) - O2).max()))
    src = [proj(z, X)]; dst = [uv]
    for o in ph["outline"]: src.append(s2[np.argmin(((s2 - o) ** 2).sum(1))][None]); dst.append(np.array(o, float)[None])
    m = tps_fit(np.vstack(src), np.vstack(dst), 30.0); xy = tps_apply(m, q2)
    def med(pt): x, y = map(int, pt); return np.median(lum[y - 3:y + 4, x - 3:x + 4])
    lb, lw = med(ph["black"]), med(ph["white"])
    ok = (facing > 0.45) & (HW < 0.6) & (xy[:, 0] >= 0) & (xy[:, 1] >= 0) & (xy[:, 0] < W - 1) & (xy[:, 1] < H - 1)
    idx = np.where(ok)[0]; v = np.clip((lum[xy[idx, 1].round().astype(int), xy[idx, 0].round().astype(int)] - lb) / (lw - lb), 0, 1)
    w = (facing[idx] - 0.45) ** 2; win = w > acc_w[idx]; acc_l[idx[win]] = v[win] * w[win]; acc_w[idx[win]] = w[win]
    print(f"{name}: black {lb:.2f} white {lw:.2f}, texels {len(idx)}")
    dbg = Image.open(ph["file"]).convert("RGB"); d = ImageDraw.Draw(dbg)
    az = (np.arange(MW) + 0.5) / MW * 360 - 180; el = 90 - (np.arange(MH) + 0.5) / MH * 180; AZ, EL = [a.ravel() for a in np.meshgrid(az, el)]
    for i in np.where((facing > 0.1) & (HW < 0.6) & ((np.abs(AZ % 30) < 1.1) | (np.abs(EL % 30) < 1.1)))[0]:
        d.point(tuple(xy[i]), fill=(255, 0, 0) if abs(AZ[i]) < 2 else (255, 255, 0))
    for a, b in zip(np.vstack(src), np.vstack(dst)): d.ellipse([b[0] - 3, b[1] - 3, b[0] + 3, b[1] + 3], outline=(0, 255, 0))
    dbg.save(f"bdbg_{name}.png")
seen = (acc_w > 0).reshape(MH, MW).astype(float); Lm = np.where(acc_w > 0, acc_l / np.maximum(acc_w, 1e-9), 0).reshape(MH, MW)
Lm = ndi.gaussian_filter(Lm * seen, 1.2) / np.maximum(ndi.gaussian_filter(seen, 1.2), 1e-6) * seen   # soften photo noise and seams between photos
conf = (acc_w > 0).reshape(MH, MW).astype(float)
conf = ndi.gaussian_filter(ndi.binary_erosion(conf > 0, iterations=2).astype(float), 1.5)   # fade out toward the edge of what the photos saw
img = np.zeros((MH, MW, 3), np.uint8); img[..., 0] = (Lm * 255).clip(0, 255); img[..., 1] = (conf * 255).clip(0, 255)
Image.fromarray(img).save("bodymap.png")

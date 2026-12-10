"""Projects the photos onto a longitude/latitude map of the model's head.
Per photo: fit a scaled-orthographic view to the landmarks near the eyeballed view in photos.json, then a smooth thin-plate-spline warp toward them,
and sample the photo inside its black-cap polygon for each map texel that faces the camera, with brightness normalised within the cap.
Texels no photo sees take the mirrored side. Writes headmap.png (R = brightness, G = seen or mirrored, B = seen) and dbg_<photo>.png (the head grid drawn on each photo)."""
import json, numpy as np
from scipy.optimize import least_squares
from scipy import ndimage as ndi
from scipy.spatial.transform import Rotation as Rot
from PIL import Image, ImageDraw
L = {k: np.array([v["x"], v["y"], v["z"]]) if isinstance(v, dict) else v for k, v in json.load(open("landmarks3d.json")).items()}
S = np.load("headsurf.npy"); Q = S[..., :3].reshape(-1, 3); N = S[..., 3:6].reshape(-1, 3); CAPM = (S[..., 6] < 0.12).reshape(-1)
CH = L["CH"]; MH, MW = S.shape[:2]
photos = json.load(open("photos.json"))
def look(d):
    z = -d / np.linalg.norm(d); x = np.cross(z, [0, 1, 0]); x /= np.linalg.norm(x); return np.stack([x, np.cross(z, x), z])
def P(p, X): R = Rot.from_rotvec(p[:3]).as_matrix(); return p[3] * (R @ X.T).T[:, :2] + p[4:6]
def tps_fit(src, dst, lam=300.0):
    n = len(src); K = np.linalg.norm(src[:, None] - src[None], axis=2); K = np.where(K > 0, K**2 * np.log(K + 1e-12), 0) + lam * np.eye(n)
    Pm = np.hstack([np.ones((n, 1)), src]); A = np.zeros((n + 3, n + 3)); A[:n, :n] = K; A[:n, n:] = Pm; A[n:, :n] = Pm.T
    b = np.zeros((n + 3, 2)); b[:n] = dst; return src, np.linalg.solve(A, b)
def tps_apply(m, x):
    src, w = m; d = np.linalg.norm(x[:, None] - src[None], axis=2); U = np.where(d > 0, d**2 * np.log(d + 1e-12), 0)
    return U @ w[:len(src)] + w[len(src)] + x @ w[len(src) + 1:]
acc_l = np.zeros(len(Q)); acc_w = np.zeros(len(Q)); perphoto = []
for name, ph in photos.items():
    im = np.asarray(Image.open(ph["file"]).convert("RGB")).astype(float); H, W = im.shape[:2]
    feat = [k for k in ph["pts"] if k != "crown"]; X = np.stack([L[k] - CH for k in feat]); uv = np.array([ph["pts"][k] for k in feat])
    def view(az, el, roll):
        a, e = np.radians(az), np.radians(el); R0 = look(np.array([np.cos(e) * np.sin(a), np.sin(e), np.cos(e) * np.cos(a)]))
        c, s_ = np.cos(np.radians(roll)), np.sin(np.radians(roll)); return np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]]) @ R0
    g = ph["guess"]
    def res(z):
        R = view(*z[:3]); x2 = z[3] * (R @ X.T).T[:, :2] + z[4:6]
        return np.concatenate([(x2 - uv).ravel(), 10.0 * (np.array(z[:2]) - g[:2])])   # 1 px per degree away from the eyeballed view
    s0 = np.ptp(uv, 0).max() / 0.7; R0 = view(g[0], g[1], 0)
    z0 = np.concatenate([g[:2], [0, s0], uv.mean(0) - s0 * (R0 @ X.T).T[:, :2].mean(0)])
    z = least_squares(res, z0).x
    best_x = np.concatenate([Rot.from_matrix(view(*z[:3])).as_rotvec(), z[3:6]])
    p = best_x; R = Rot.from_rotvec(p[:3]).as_matrix(); v = -R[2]
    q2 = P(p, Q); facing = N @ v
    # crown: topmost silhouette point above the eye
    eye2 = P(p, (L["eyeR" if "eyeR" in feat else "eyeL"] - CH)[None])[0]
    sil = (np.abs(facing) < 0.25) & (np.abs(q2[:, 0] - eye2[0]) < 0.12 * p[3]) & (q2[:, 1] < eye2[1])
    crown2 = q2[sil][np.argmin(q2[sil][:, 1])]
    src = np.vstack([P(p, X), crown2]); dst = np.vstack([uv, ph["pts"]["crown"]])
    m = tps_fit(src, dst); xy = tps_apply(m, q2)
    ok = (facing > 0.2) & (xy[:, 0] >= 0) & (xy[:, 1] >= 0) & (xy[:, 0] < W - 1) & (xy[:, 1] < H - 1)
    ix, iy = xy[ok, 0].round().astype(int), xy[ok, 1].round().astype(int); rgb = im[iy, ix]
    notbeak = ~((rgb[:, 0] > rgb[:, 1] * 1.25) & (rgb[:, 0] > 110))
    idx = np.where(ok)[0][notbeak]; f = facing[idx]; lum = (rgb[notbeak] @ [0.3, 0.59, 0.11]) / 255
    cm = Image.new("L", (W, H), 0); ImageDraw.Draw(cm).polygon([tuple(q) for q in ph["cap"]], fill=255); cm = np.asarray(cm) > 0
    eyep = np.array(ph["pts"].get("eyeR", ph["pts"].get("eyeL"))); yy, xx = np.mgrid[:H, :W]
    eyedisk = (xx - eyep[0]) ** 2 + (yy - eyep[1]) ** 2 < (0.3 * np.linalg.norm(eyep - np.array(ph["pts"]["crown"]))) ** 2
    pink = (im[..., 0] > im[..., 2] * 1.12) & (im[..., 0] > 90)
    hs_ = np.linalg.norm(eyep - np.array(ph['pts']['crown'])); cm = ndi.binary_erosion(cm, iterations=max(2, int(0.15 * hs_)))
    usable = cm & ~eyedisk & ~pink; Lph = im @ [0.3, 0.59, 0.11] / 255
    lo = np.percentile(Lph[usable], 20); hi = max(np.percentile(Lph[usable], 98), lo + 0.5)
    inside = usable[iy[notbeak], ix[notbeak]]
    good = (f > 0.3) & inside; idx, f, lum = idx[good], f[good], lum[good]
    print(name, "cap lum p10/p97", round(lo, 2), round(hi, 2), "texels", len(idx))
    v = np.clip((lum - lo) / (hi - lo), 0, 1); w = (f - 0.3) ** 2
    acc_l[idx] += w * v; acc_w[idx] += w
    # debug: photo with the model's head grid warped onto it
    dbg = Image.open(ph["file"]).convert("RGB"); d = ImageDraw.Draw(dbg)
    az = (np.arange(MW) + 0.5) / MW * 360 - 180; el = 90 - (np.arange(MH) + 0.5) / MH * 180
    AZ, EL = np.meshgrid(az, el); AZ = AZ.ravel(); EL = EL.ravel()
    for i in np.where((facing > 0.1) & ((np.abs(AZ % 30) < 0.6) | (np.abs(EL % 15) < 0.6)))[0]:
        x, y = xy[i]; col = (255, 0, 0) if abs(AZ[i]) < 1 or abs(abs(AZ[i]) - 90) < 1 else ((0, 0, 255) if abs(EL[i]) < 1 else (255, 255, 0))
        d.point((x, y), fill=col)
    for k, (a_, b_) in enumerate(zip(src, dst)):
        d.ellipse([b_[0] - 3, b_[1] - 3, b_[0] + 3, b_[1] + 3], outline=(0, 255, 0)); d.line([tuple(tps_apply(m, a_[None])[0]), tuple(b_)], fill=(0, 255, 0))
    dbg.save(f"dbg_{name}.png")
    print(f"{name}: rigid fit max err {np.abs(P(p, X) - uv).max():.1f}px")
Lm = np.where(acc_w > 0, acc_l / np.maximum(acc_w, 1e-9), 0).reshape(MH, MW); seen = (acc_w > 0).reshape(MH, MW)
mir = ~seen & seen[:, ::-1]; Lm[mir] = Lm[:, ::-1][mir]; seen2 = seen | mir
img = np.zeros((MH, MW, 3), np.uint8); img[..., 0] = (Lm * 255).clip(0, 255); img[..., 1] = seen2 * 255; img[..., 2] = seen * 255
Image.fromarray(img).save("headmap.png")

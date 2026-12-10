"""Camera fitting and thin-plate-spline warp shared by mapper.py and bodymapper.py."""
import numpy as np
def look(d):
    z = -d / np.linalg.norm(d); x = np.cross(z, [0, 1, 0]); x /= np.linalg.norm(x); return np.stack([x, np.cross(z, x), z])
def tps_fit(src, dst, lam=30.0):
    n = len(src); K = np.linalg.norm(src[:, None] - src[None], axis=2); K = np.where(K > 0, K**2 * np.log(K + 1e-12), 0) + lam * np.eye(n)
    Pm = np.hstack([np.ones((n, 1)), src]); A = np.zeros((n + 3, n + 3)); A[:n, :n] = K; A[:n, n:] = Pm; A[n:, :n] = Pm.T
    b = np.zeros((n + 3, 2)); b[:n] = dst; return src, np.linalg.solve(A, b)
def tps_apply(m, x):
    src, w = m; d = np.linalg.norm(x[:, None] - src[None], axis=2); U = np.where(d > 0, d**2 * np.log(d + 1e-12), 0)
    return U @ w[:len(src)] + w[len(src)] + x @ w[len(src) + 1:]
def view(az, el, roll):
    a, e = np.radians(az), np.radians(el); R0 = look(np.array([np.cos(e) * np.sin(a), np.sin(e), np.cos(e) * np.cos(a)]))
    c, s_ = np.cos(np.radians(roll)), np.sin(np.radians(roll)); return np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]]) @ R0

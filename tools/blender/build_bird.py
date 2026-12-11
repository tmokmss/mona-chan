"""Models the bird's body in Blender from the blueprint profiles (profiles.json, from profiles.py), the way a modeller lofts a body over side, top and front drawings:
rings of a quad mesh at stations along the body, each ring as tall as the side outline at that depth and as wide as the top outline, its width at each height
held inside the front outline. Subdivision surface smooths it. The face is closed where the beak (a separate part in index.html) attaches.
Writes body.glb (page units, body frame: x = the bird's left, y up, z forward) and body.json (landmarks).
usage: blender -b -P build_bird.py"""
import bpy, bmesh, json, math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
PR = json.loads((HERE / "profiles.json").read_text())
Y0 = None                    # set below: the belly bottom goes to y = BELLY
BELLY, ZSHIFT = -0.58, 0.1
STATIONS, RING, P_BODY, P_TAIL = 72, 40, 2.3, 4.0
FACE_W, FACE_TAPER, FACE_Z, FACE_Y0, FACE_Y1 = 0.205, 0.3, 0.62, 0.3, 0.45

def smooth(a, s=3):
    a = np.array([np.nan if v is None else v for v in a], float); ok = ~np.isnan(a)
    idx = np.arange(len(a)); a = np.interp(idx, idx[ok], a[ok]) if ok.any() else a
    k = np.exp(-0.5 * (np.arange(-3 * s, 3 * s + 1) / s) ** 2); k /= k.sum()
    pad = np.pad(a, 3 * s, mode="edge"); return np.convolve(pad, k, "valid"), ok

def main():
    z = np.array(PR["side"]["z"]); top, ok_t = smooth(PR["side"]["top"], 2); bot, ok_b = smooth(PR["side"]["bottom"], 2)
    half = np.nanmean([smooth(PR["top"]["half"], 2)[0], smooth(PR["bottom"]["half"], 2)[0]], 0)
    fy = np.array(PR["front"]["y"]); fhalf = np.nanmean([smooth(PR["front"]["half"], 2)[0], smooth(PR["back"]["half"], 2)[0]], 0)
    have = ok_t & ok_b
    z_front, z_back = PR["side"]["face"], z[have].min()   # the face, where the beak attaches, and the tail tip
    global Y0; Y0 = bot[have].min() - BELLY
    st = np.linspace(z_front, z_back, STATIONS)
    T = lambda q: np.interp(-q, -z, top); B = lambda q: np.interp(-q, -z, bot); Hw = lambda q: np.interp(-q, -z, half)
    Fw = lambda y: np.interp(y, fy, fhalf)
    tail_root = -0.55
    # the face narrows toward the beak above the cheeks, so the eyes sit inside the outline seen from the front (the cheeks bulge out below and behind them)
    def face(q, y):
        yp, zp = y - Y0, q + ZSHIFT
        lim = FACE_W - FACE_TAPER * max(0.0, zp - FACE_Z)
        t = min(1.0, max(0.0, (yp - FACE_Y0) / (FACE_Y1 - FACE_Y0))); t = t * t * (3 - 2 * t)
        return lim + (1 - t) * 10
    verts = []
    for s in st:
        yt, yb, w = T(s), B(s), Hw(s); yc, b = (yt + yb) / 2, max(1e-3, (yt - yb) / 2)
        p = P_BODY + (P_TAIL - P_BODY) * min(1, max(0, (tail_root - s) / 0.25))
        for j in range(RING):
            th = 2 * math.pi * j / RING; c, sn = math.cos(th), math.sin(th)
            y = yc + b * math.copysign(abs(c) ** (2 / p), c)
            x = w * math.copysign(abs(sn) ** (2 / p), sn)
            if s > tail_root: x = math.copysign(min(abs(x), Fw(y), face(s, y)), x)   # held inside the front outline at this height
            verts.append((x, y - Y0, s + ZSHIFT))
    bm = bmesh.new(); V = [bm.verts.new(v) for v in verts]
    for i in range(STATIONS - 1):
        for j in range(RING):
            a, b_, c, d = i * RING + j, i * RING + (j + 1) % RING, (i + 1) * RING + (j + 1) % RING, (i + 1) * RING + j
            bm.faces.new((V[a], V[d], V[c], V[b_]))
    for i, sign in ((0, 1), (STATIONS - 1, -1)):        # close both ends with a fan around a centre point
        ring = V[i * RING:(i + 1) * RING]; cen = bm.verts.new(tuple(np.mean([v.co for v in ring], 0) + np.array([0, 0, 0.02 * sign])))
        for j in range(RING):
            f = (ring[j], ring[(j + 1) % RING], cen) if sign > 0 else (ring[(j + 1) % RING], ring[j], cen)
            bm.faces.new(f)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new("body"); bm.to_mesh(me); bm.free()
    for o in list(bpy.data.objects): bpy.data.objects.remove(o)
    ob = bpy.data.objects.new("body", me); bpy.context.scene.collection.objects.link(ob)
    bpy.context.view_layer.objects.active = ob; ob.select_set(True)
    sub = ob.modifiers.new("sub", "SUBSURF"); sub.levels = 2; sub.render_levels = 2
    bpy.ops.object.modifier_apply(modifier="sub")
    bpy.ops.object.shade_smooth()
    bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(66), island_margin=0.003)
    bpy.ops.object.mode_set(mode="OBJECT")
    # a placeholder textured material, so the exporter keeps the uv map (finish.py paints the real texture)
    img = bpy.data.images.new("tex", 8, 8); mat = bpy.data.materials.new("body"); mat.use_nodes = True
    tn = mat.node_tree.nodes.new("ShaderNodeTexImage"); tn.image = img
    mat.node_tree.links.new(tn.outputs["Color"], mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"]); ob.data.materials.append(mat)
    # glTF is y-up already in Blender's exporter convention (it converts z-up to y-up); our coordinates are y-up, so rotate the object to Blender's z-up first
    ob.rotation_euler = (math.pi / 2, 0, 0); bpy.ops.object.transform_apply(rotation=True)
    bpy.ops.export_scene.gltf(filepath=str(HERE / "body.glb"), export_format="GLB", use_selection=True, export_yup=True, export_normals=True, export_texcoords=True)
    lm = {"Y0": float(Y0), "zshift": ZSHIFT, "z_front": float(z_front + ZSHIFT)}
    (HERE / "body.json").write_text(json.dumps(lm))
    print("built", len(me.vertices), "vertices")

main()

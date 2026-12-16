"""Bind the finished Blender sculpt in glTF space (+Y up, +Z bill).

Run after finish.py, or on its own to refit and repack the skeleton.
blender -b -P rig.py -- /absolute/path/mona.blend also builds a native
editable armature. Keep the bind matrices axis-aligned in glTF so a page
rotation is always in bird axes, independent of Blender's bone roll.
"""
from pathlib import Path
import json
import struct
import subprocess
import sys
import tempfile
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from feet import ease, feet, unit
from wings import wing
from tail import FAN_BED, TIP, feathers as tail_feathers, rump, tail_bones

MODEL = HERE.parents[1]/'model/mona.glb'
SIDES = (('R', -1), ('L', 1))


# Prototype in a common perched frame. H excludes toes and tail. Coordinates
# are aft, down and lateral percentages measured from the crown / toe plane.
HEIGHT = 1.10143


def perched(aft, down, left=0):
    return np.array([0., .63617, .33420])+np.array([left, -down, -aft])*HEIGHT/100


PELVIS = perched(26.5, 52.2)
STANCE = np.array([0., -.4956, .0785])
PITCH = np.radians(-1.65)
c, s = np.cos(PITCH), np.sin(PITCH)
POSTURE = np.array([[.963, 0, 0], [0, c*1.018, -s], [0, s*1.018, c]])


def internal(aft, down, left=0):
    """Undo the page's perched pitch and feather envelope scale."""
    return STANCE+np.linalg.solve(POSTURE, perched(aft, down, left)-STANCE)


# T1 to occiput, with the lower cervical loop forward of the shoulder.
CERVICAL = [(8.2, 26.5), (12.5, 28.1), (16.5, 30.1), (20.0, 33.0),
            (23.0, 36.5), (25.9, 40.0), (29.2, 43.1), (33.5, 43.9),
            (36.5, 40.6), (36.8, 36.2), (34.1, 32.6), (30.2, 30.2),
            (26.0, 28.3), (22.4, 25.7), (19.6, 22.0)]


class Rig:
    def __init__(self, meta):
        self.joints = {}
        self.hip = PELVIS
        self.height = HEIGHT
        # Neutral head translation is part of the page's posture fit.
        spine = np.array([internal(-aft, down) for aft, down in CERVICAL])
        # The head settles into the ruff on the first frame. Undo that
        # offset in the bind frame, gradually along the cervical chain.
        spine += np.linspace(0, 1, len(spine))[:, None]*[0, .037, .012]
        self.bone('Pelvis', None, PELVIS, internal(41.2, 60.4))
        self.bone('Trunk', 'Pelvis', PELVIS, spine[0])
        eye = np.mean([meta['eyeL'], meta['eyeR']], axis=0)
        self.center = np.array([0, eye[1]-.02, eye[2]-.09])
        # The finish in the viewer inflates eye landmarks 3.5% about
        # the original head centre. Use the same post-fit socket frame.
        self.pivot = self.center+.035*np.array([0, .02, .09])+[0, -.142, -.13]
        # Keep the authored facial coordinates local to the cranium.
        # Only the occipital joint rotates. FaceFrame has no animation.
        parent = 'Trunk'
        for i, (a, b) in enumerate(zip(spine, spine[1:]), 1):
            parent = self.bone(f'Neck{i}', parent, a, b)
        for j in range(24):
            # Independent skin resolution. Attach each sliding collar band
            # to the cervical interval containing its arc station.
            i, t = divmod((j+.5)*(len(spine)-1)/24, 1)
            a, b = spine[int(i):int(i)+2]
            u = a+t*(b-a)
            self.bone(f'Ruff{j+1}', f'Neck{int(i)+1}', u, u+[0, .016, 0])
        self.bone('Skull', parent, spine[-1], self.center)
        self.bone('FaceFrame', 'Skull', self.pivot, self.center)
        # Craniofacial hinge below the culmen and commissure at the gape.
        by, bz = meta['beak']['base']
        ty, tz = meta['beak']['tip']
        self.bone('UpperBill', 'FaceFrame', [0, by+.0674, bz-.0244], [0, ty, tz])
        self.bone('Mandible', 'FaceFrame', [0, by-.042639, bz-.01345], [0, ty-.022, tz-.01])

        for side, sign in SIDES:
            s = internal(-15.1, 40.4, sign*17.6)
            e = internal(10.6, 52.2, sign*25.7)
            w = internal(-15.9, 34.7, sign*26.9)
            carpals = internal(.4, 42.4, sign*31.4)
            self.bone('Humerus'+side, 'Trunk', s, e)
            self.bone('Scapular'+side, 'Humerus'+side, s, internal(16.3, 42.4, sign*14.3))
            self.bone('Ulna'+side, 'Humerus'+side, e, w)
            self.bone('Hand'+side, 'Ulna'+side, w, carpals)
            self.bone('WingDigit'+side, 'Hand'+side, carpals, internal(11.8, 48.2, sign*31.8))
            self.bone('SecondaryCoverts'+side, 'Ulna'+side, e, e+[0, .018, -.096])
            self.bone('PrimaryCoverts'+side, 'Hand'+side, w, w+[0, -.035, -.15])
        # Separate the bony joint inside the rump from the point at which
        # the quills emerge from the body. Keep the closed fan registration.
        self.bone('Pygostyle', 'Trunk', internal(52.2, 73.5), internal(59.6, 71.0))
        self.bone('FanBed', 'Pygostyle', FAN_BED, TIP)
        tail_bones(self)

    def bone(self, name, parent, head, tail):
        self.joints[name] = (len(self.joints), parent, np.array(head), np.array(tail))
        return name

    def pack(self, weights):
        names, values = zip(*weights.items())
        w = np.array(values).T
        ids = np.array([self.joints[n][0] for n in names])
        if len(ids) < 4:
            w = np.pad(w, ((0, 0), (0, 4-len(ids))))
            ids = np.pad(ids, (0, 4-len(ids)))
        indices = np.argsort(-w, axis=1, kind='stable')[:, :4]
        w = np.take_along_axis(w, indices, axis=1)
        assert np.allclose(w.sum(axis=1), 1, atol=2e-5) and w.min() >= -1e-6
        return np.column_stack((ids[indices], np.maximum(w, 0)))

    def mantle(self, points):
        """Fit the rings of the sliding ruff to the cheek and socket seams."""
        c = self.center
        d = np.array([0, .24, .22])
        u = ease(-.02, .20, (points-c+d) @ unit(d))
        p = (points+.035*u[:, None]*(points-c)).astype('f').astype(float)
        x, y, z = abs(p[:, 0]), p[:, 1], p[:, 2]
        angle = np.arcsin(np.clip(unit(p-self.pivot) @ unit(np.array([0, .142, .130])), -1, 1))
        t = np.clip((angle+1.015)/1.66, 0, 1)
        k = .125
        down = np.where(t < k, t*t/(2*k*(1-k)),
                        np.where(t > 1-k, 1-(1-t)**2/(2*k*(1-k)), (t-k/2)/(1-k)))
        side = ease(.032, .148, x)*ease(.998, .89, z)
        radius = np.hypot((z-.751)*.847, y-.406)+.038*ease(.374, .483, y)
        w = down+(1-down)*side*ease(.466, .015, radius)
        # Reserve the rigid socket bed. This also pins the enamel edges.
        w += (1-w)*ease(.136, .068, np.hypot(y-c[1]-.008, z-c[2]-.108))*ease(.076, .136, x)
        w[w <= .001] = 0
        jaw = ease(.809, .946, z)*ease(.177, .048, x)*ease(.147, .294, y)*ease(.426, .318, y)
        brow = ease(.826, .933, z)*ease(.169, .072, x)*ease(.384, .493, y)*ease(.658, .582, y)
        # Blend the bill into the skull portion only.
        bands = np.maximum(0, 1-abs(25*w[:, None]-np.arange(26)))
        groups = dict(zip(['Trunk', *(f'Ruff{i}' for i in range(1, 25)), 'Skull'], bands.T))
        groups['Mandible'] = jaw*groups['Skull']
        groups['UpperBill'] = brow*groups['Skull']
        groups['Skull'] *= 1-jaw-brow
        return self.pack(groups), w, down

    def skin(self, points, triangles):
        # Split only shared vertices. The original order of triangles and
        # all UV seams survive, including the sampling order for down.
        p = points[triangles].mean(axis=1)
        x, y, z = p.T
        across = np.arctan2(abs(x), y+.035-.40*z)
        onwing = ((2*(.417-z)-1)**4+((across-1.103)/.955)**2 < 1) & (abs(x) > .037)
        seam = np.intersect1d(triangles[onwing], triangles[~onwing])
        source = np.r_[np.arange(len(points)), seam]
        remap = np.arange(len(points))
        remap[seam] = np.arange(len(points), len(source))
        faces = triangles.copy()
        faces[onwing] = remap[faces[onwing]]
        pts = points[source]
        skin, mantle, down = self.mantle(pts)
        wings = []
        for side, sign in SIDES:
            tris = faces[onwing & (sign*x > 0)]
            idx, inv = np.unique(tris.ravel(), return_inverse=True)
            # Only the sampling index references these vertices. Root
            # the short down here on the same skin as the flank, including
            # the moving neck muscles above the scapulars.
            wings.append((side, idx, inv.reshape(-1, 3)))
        return source, faces, skin, mantle, down, wings


def normals(p, faces):
    a, b, c = p[faces].transpose(1, 0, 2)
    out = np.zeros_like(p)
    n = np.cross(b-a, c-a)
    for i in range(3):
        np.add.at(out, faces[:, i], n)
    return unit(out)


def unpack(blob):
    length = struct.unpack_from('<I', blob, 12)[0]
    return json.loads(blob[20:20+length]), blob[28+length:]


def compact(blob, *, unpacking=False):
    """Authoring dependency only. The page uses the decoder shipped with three."""
    command = ['node', str(HERE / 'compact.cjs')]
    if unpacking:
        command.append('--unpack')
    return subprocess.run(command, input=blob, stdout=subprocess.PIPE, check=True).stdout


def sculpt(blob):
    """Restore the exact welded input for texture-only rebakes or refitting."""
    doc, data = unpack(blob)
    if 'skins' not in doc:
        return blob
    if 'EXT_meshopt_compression' in doc.get('extensionsRequired', []):
        doc, data = unpack(compact(blob, unpacking=True))
    header = doc['asset']['extras']['sculpt']
    # The sculpt accessors form the prefix. Only seam duplicates at the
    # ends of arrays and the rewired face indices need undoing.
    src = bytearray(header['buffers'][0]['byteLength'])
    for i, old in enumerate(header['bufferViews']):
        new = doc['bufferViews'][i]
        n, a, b = old['byteLength'], old['byteOffset'], new['byteOffset']
        src[a:a+n] = data[b:b+n]
    mesh = doc['meshes'][0]
    vertices = header['accessors'][mesh['primitives'][0]['attributes']['POSITION']]['count']
    idx = header['accessors'][header['meshes'][0]['primitives'][0]['indices']]
    faces = np.frombuffer(src, '<u4', idx['count'], header['bufferViews'][idx['bufferView']]['byteOffset'])
    dup = faces >= vertices
    faces[dup] = np.array(mesh['extras']['seam'])[faces[dup]-vertices]
    return assemble(header, src)


def assemble(doc, data):
    header = json.dumps(doc, separators=(',', ':')).encode()
    header += b' '*(-len(header) % 4)
    return (struct.pack('<4sIII4s', b'glTF', 2, 28+len(header)+len(data), len(header), b'JSON') +
            header + struct.pack('<I4s', len(data), b'BIN\0') + data)


def bind(blob, meta):
    rig = Rig(meta)
    legs, colors, tris, joints, flex = feet(rig, meta)
    doc, data = unpack(sculpt(blob))
    old = json.loads(json.dumps(doc))
    views, acc = doc['bufferViews'], doc['accessors']
    mesh = doc['meshes'][0]
    prim = mesh['primitives'][0]
    attr = prim['attributes']

    def values(i):
        a = old['accessors'][i]
        n = {'SCALAR': 1, 'VEC3': 3, 'VEC2': 2}[a['type']]
        v = views[a['bufferView']]
        return np.frombuffer(data, '<f4' if a['componentType'] == 5126 else '<u4',
                             n*a['count'], v['byteOffset']).reshape(-1, n)

    points = values(attr['POSITION'])
    faces = values(prim['indices']).reshape(-1, 3)
    source, faces, skin, mantle, down, wings = rig.skin(points, faces)
    mesh.update(name='Plumage', extras={'seam': source[len(points):].tolist()})
    # Retain the embedded PNG verbatim.
    parts = [data[v['byteOffset']:v['byteOffset']+v['byteLength']] for v in views]
    parts[acc[prim['indices']]['bufferView']] = faces.tobytes()
    acc[prim['indices']]['max'] = [int(faces.max())]
    for i in attr.values():
        parts[acc[i]['bufferView']] = values(i)[source].tobytes()
        acc[i]['count'] = len(source)

    def put(array, kind='VEC3', dtype='<f4', bounds=False):
        a = np.ascontiguousarray(array, dtype=dtype)
        item = dict(bufferView=len(views), componentType={'<f4': 5126, '<u2': 5123, '<u4': 5125}[dtype],
                    count=len(a), type=kind)
        if bounds:
            item.update(min=a.min(axis=0).tolist(), max=a.max(axis=0).tolist())
        acc.append(item)
        views.append(dict(buffer=0))
        parts.append(a.tobytes())
        return len(acc)-1

    def weights(w):
        return dict(JOINTS_0=put(w[:, :4], 'VEC4', '<u2'), WEIGHTS_0=put(w[:, 4:], 'VEC4'))

    # Keep the welded sculpt's sampling order for texture baking and the
    # seeded down distribution. Only the trimmed index is drawn or exported
    # as a primitive. The static flank closes its perimeter.
    covered = np.zeros(len(source), bool)
    for _, idx, _ in wings:
        covered[idx] = True
    mesh['extras']['sculptIndex'] = prim['indices']
    trunk, cap, coat, rings, roots_, rim = rump(rig, points[source], faces[~covered[faces[:, 0]]])
    prim['indices'] = put(trunk.ravel(), 'SCALAR', '<u4')
    attr.update(weights(skin), _MANTLE=put(mantle, 'SCALAR'), _DOWN=put(down, 'SCALAR'))
    nodes = doc['nodes'] = [dict(name='Plumage', mesh=0, skin=0)]
    roots = doc['scenes'][0]['nodes'] = [0]

    def surface(name, p, n, c, indices, w, roughness=1):
        attrs = dict(POSITION=put(p, bounds=True), NORMAL=put(n), COLOR_0=put(c), **weights(w))
        idx = put(indices.ravel(), 'SCALAR', '<u4')
        mat = dict(pbrMetallicRoughness=dict(roughnessFactor=roughness, metallicFactor=0))
        primitive = dict(attributes=attrs, indices=idx, material=len(doc['materials']))
        doc['materials'].append(mat)
        roots.append(len(nodes))
        nodes.append(dict(name=name, mesh=len(doc['meshes']), skin=0))
        doc['meshes'].append(dict(name=name, primitives=[primitive]))

    surface('Feet', legs, normals(legs, tris), colors, tris, joints, .59)
    foot = doc['meshes'][-1]
    foot['extras'] = dict(targetNames=['FlexR', 'FlexL'])
    foot['weights'] = [0, 0]
    targets = foot['primitives'][0]['targets'] = []
    for start, change in flex.values():
        # Sparse glTF deltas leave the toes and opposite leg untouched.
        delta = np.zeros_like(legs)
        delta[start:start+len(change)] = change
        dn = normals(legs+delta, tris)-normals(legs, tris)
        target = {}
        for semantic, difference in [('POSITION', delta), ('NORMAL', dn)]:
            active = np.flatnonzero(np.linalg.norm(difference, axis=1) > 1e-7)
            view = len(views)
            views.extend([dict(buffer=0), dict(buffer=0)])
            parts.extend([active.astype('<u2').tobytes(), difference[active].astype('<f4').tobytes()])
            sparse = dict(count=len(active), indices=dict(bufferView=view, componentType=5123),
                          values=dict(bufferView=view+1))
            target[semantic] = len(acc)
            acc.append(dict(componentType=5126, type='VEC3', count=len(legs), sparse=sparse,
                            min=difference.min(axis=0).tolist(), max=difference.max(axis=0).tolist()))
        targets.append(target)
    # The flank shares the original cut perimeter with the trunk.
    for side, idx, triangles in wings:
        p = points[source[idx]].astype(float)
        n = values(attr['NORMAL'])[source[idx]].astype(float)
        x, y, z = p.T
        edge = np.isin(source[idx], source[len(points):])
        depth = ease(0, .21, .99-(2*(.417-z)-1)**4-((np.arctan2(abs(x), y+.035-.40*z)-1.103)/.955)**2)
        depth[edge] = 0
        # Smooth the relief of the long folded shafts off the newly
        # exposed flank, holding the feather seam fixed. Average across UVs.
        _, ids = np.unique(p, axis=0, return_inverse=True)
        ids = ids.ravel()
        i = ids[triangles].ravel()
        j = np.roll(triangles, 1, axis=1).ravel()
        def soften(v):
            avg = np.stack([np.bincount(i, weights=col[j]) for col in v.T], axis=1)
            return avg[ids]/np.bincount(i)[ids, None]

        flank = p-.010*n*depth[:, None]
        soft = n.copy()
        for _ in range(18):
            flank += .42*depth[:, None]*(soften(flank)-flank)
            soft += .51*(soften(soft)-soft)
        pale = (ease(-.086, -.203, y-.31*z)*ease(.085, .18, abs(x)))[:, None]
        color = [.14, .137, .14]+pale*[.61, .575, .53]
        surface('Flank'+side, flank, unit(soft), color, triangles,
                rig.mantle(p)[0])
        doc['meshes'][-1]['extras'] = dict(source=idx.tolist())
        feathers, color, quads, weights_, bed, web, info = wing(rig, side, 1 if side == 'L' else -1, flank)
        surface('Flights'+side, feathers, normals(feathers, quads), color, quads, weights_)
        doc['meshes'][-1]['extras'] = info
        doc['meshes'][-1]['primitives'][0]['attributes'].update(_BED=put(bed), _WEB=put(web))
        doc['materials'][-1]['doubleSided'] = True

    surface('Rump', cap, normals(cap, rings), coat, rings, roots_)
    doc['meshes'][-1]['extras'] = rim
    tail, color, shells, bindings, web, info = tail_feathers(rig)
    surface('Rectrices', tail, normals(tail, shells), color, shells, bindings)
    doc['meshes'][-1]['extras'] = info
    doc['meshes'][-1]['primitives'][0]['attributes']['_WEB'] = put(web)

    offset = len(nodes)
    inv = []
    for name, (i, parent, head, tail) in rig.joints.items():
        pos = head.copy()
        if parent:
            j, _, base, _ = rig.joints[parent]
            nodes[offset+j].setdefault('children', []).append(offset+i)
            pos = pos-base
        else:
            roots.append(offset+i)
        nodes.append(dict(name=name, translation=pos.tolist(), extras=dict(tip=(tail-head).tolist())))
        m = np.eye(4)
        m[3, :3] = -head
        inv.append(m)
    doc['skins'] = [dict(name='Mona', skeleton=offset, joints=list(range(offset, len(nodes))),
                         inverseBindMatrices=put(inv, 'MAT4'))]
    doc['asset']['extras'] = dict(sculpt=old)
    doc['scenes'][0]['extras'] = dict(rail=rig.rail)
    out = bytearray()
    for v, part in zip(views, parts):
        v.update(byteOffset=len(out), byteLength=len(part))
        out.extend(part)
        out.extend(bytes(-len(out) % 4))
    doc['buffers'][0]['byteLength'] = len(out)
    return assemble(doc, out)


if __name__ == '__main__':
    meta = json.loads(MODEL.with_suffix('.json').read_text())
    ordinary = bind(MODEL.read_bytes(), meta)
    MODEL.write_bytes(compact(ordinary))
    if '--' in sys.argv:
        import bpy
        from mathutils import Vector
        bpy.ops.wm.read_factory_settings(use_empty=True)
        # Blender's bundled importer need not support meshopt or WebP.
        with tempfile.TemporaryDirectory() as folder:
            editable = Path(folder) / 'mona.glb'
            editable.write_bytes(ordinary)
            bpy.ops.import_scene.gltf(filepath=str(editable))
        obj = next(o for o in bpy.context.scene.objects if o.type == 'ARMATURE')
        bpy.context.view_layer.objects.active = obj
        obj.show_in_front = True
        bpy.ops.object.mode_set(mode='EDIT')
        for b in obj.data.edit_bones:
            x, y, z = b['tip']
            b.tail = b.head+Vector((x, -z, y))
            b.use_connect = b.parent is not None and (b.head-b.parent.tail).length < 1e-6
        bpy.ops.object.mode_set(mode='OBJECT')
        bpy.ops.wm.save_as_mainfile(filepath=sys.argv[sys.argv.index('--')+1])

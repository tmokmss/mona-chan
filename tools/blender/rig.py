"""Bind the finished Blender sculpt in glTF space (+Y up, +Z bill).

Run after finish.py, or on its own to refit the skeleton using only numpy.
blender -b -P rig.py -- /absolute/path/mona.blend also builds a native
editable armature. Keep the bind matrices axis-aligned in glTF so a page
rotation is always in bird axes, independent of Blender's bone roll.
"""
from pathlib import Path
import json
import struct
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from feet import ease, feet, unit

MODEL = HERE.parents[1]/'model/mona.glb'
SIDES = (('R', -1), ('L', 1))


class Rig:
    def __init__(self, meta):
        self.joints = {}
        hip = np.mean(meta['legRoots'], axis=0)
        self.bone('Pelvis', None, [0, -.085, .028], [0, -.157, -.245])
        self.bone('Trunk', 'Pelvis', hip, [0, .045, .244])
        eye = np.mean([meta['eyeL'], meta['eyeR']], axis=0)
        self.center = np.array([0, eye[1]-.02, eye[2]-.09])
        # The finish in the viewer inflates eye landmarks 3.5% about
        # the original head centre. Use the same post-fit socket frame.
        self.pivot = self.center+.035*np.array([0, .02, .09])+[0, -.142, -.13]
        # The caudal loop folds forward over the crop. The upper loop
        # doubles back below the occiput, leaving slack for extension.
        spine = [[0, .016, .222], [0, .025, .378], [0, .072, .519],
                 [0, .153, .572], [0, .239, .479], [0, .307, .493], self.pivot]
        parent = 'Trunk'
        for i, (a, b) in enumerate(zip(spine, spine[1:]), 1):
            parent = self.bone(f'Neck{i}', parent, a, b)
            # Plumes slide over vertebrae. Skin the outer ruff to offset
            # joints, so the short inner S can curl without a skin pinch.
            for j in range(4):
                u = np.array(a)+(np.array(b)-a)*(j+.5)/4
                self.bone(f'Ruff{(i-1)*4+j+1}', parent, u, u+[0, .016, 0])
        self.bone('Skull', parent, self.pivot, self.center)
        # Craniofacial hinge below the culmen and commissure at the gape.
        by, bz = meta['beak']['base']
        ty, tz = meta['beak']['tip']
        self.bone('UpperBill', 'Skull', [0, by+.0674, bz-.0244], [0, ty, tz])
        self.bone('Mandible', 'Skull', [0, by-.042639, bz-.01345], [0, ty-.022, tz-.01])

        for side, sign in SIDES:
            s = [sign*.267, .11, .326]
            e = [sign*.318, -.005, -.012]
            w = [sign*.374, .052, .276]
            self.bone('Humerus'+side, 'Trunk', s, e)
            self.bone('Scapular'+side, 'Humerus'+side, s, [sign*.301, .136, .153])
            self.bone('Ulna'+side, 'Humerus'+side, e, w)
            self.bone('Hand'+side, 'Ulna'+side, w, [sign*.291, -.104, -.073])
            self.bone('SecondaryCoverts'+side, 'Ulna'+side, e, [sign*.31, .013, -.108])
            self.bone('PrimaryCoverts'+side, 'Hand'+side, w, [sign*.34, .017, .126])
        self.bone('Pygostyle', 'Trunk', [0, -.225, -.415], [0, -.304, -.596])
        for i in range(12):
            g = (i-5.5)/5.5
            self.bone(f'Tail{i}', 'Pygostyle', [g*.062, -.311, -.595], [g*.096, -.538, -1.065])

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

    def flight(self, side, sign):
        """Overlapping flight feathers sprout along two different bones.

        The folded envelope hides these inner vanes. Each can pivot on
        its own shaft as the wrist extends, independently of the coverts.
        """
        pos, color, faces, weights = [], [], [], []
        u, v = np.meshgrid(np.linspace(0, 1, 29), np.linspace(-1, 1, 13), indexing='ij')
        i = np.arange(28)[:, None]*13+np.arange(12)
        indices = np.stack((i, i+1, i+13, i+1, i+14, i+13), axis=2).reshape(-1, 3)
        for primary in (False, True):
            label, parent = ('Primary', 'Hand') if primary else ('Secondary', 'Ulna')
            _, _, a, b = self.joints[parent+side]
            for j in range(9):
                t = j/8
                root = a+(b-a)*(.04+t*.81)
                axis = unit(np.array([-sign*(.23+.063*t), -.34-.11*t, -1]))
                length = .657-.141*t if primary else .422+.188*t
                joint = self.bone(label+str(j)+side, parent+side, root, root+length*axis)
                width = .083 if primary else .067
                across = unit(np.cross(axis, [sign, 0, 0]))
                up = np.cross(across, axis)
                profile = width*(.47+.53*ease(0, .45, u))*np.maximum(0, 1-u**(5 if primary else 8))**.56
                camber = .007*(1-v*v)-.020*u**2+.009*v*sign
                p = (root+u[..., None]*length*axis+(profile*v)[..., None]*across
                     +camber[..., None]*up)
                # Pale horn edge and a narrow raised rachis.
                shaft = np.exp(-(v/.11)**2)
                grey = (.083+.034*(1-u)+.018*shaft+.014*np.cos(85*u-9*abs(v)))*(.93+.09*v)
                c = grey[..., None]*[1, .99, 1.06]+ease(.77, 1, v*sign)[..., None]*[.37, .354, .336]

                def vane(points, colors):
                    pos.append(points.reshape(-1, 3))
                    color.append(colors.reshape(-1, 3))
                    faces.append(indices+(len(pos)-1)*u.size)
                    weights.append(self.pack({joint: np.ones(u.size)}))

                # Rounded coverts on both faces of the wrist. Each shorter
                # row rides on the shaft underneath and overlaps its neighbour.
                edge = ease(.73, .99, abs(v))
                tip = ease(.88, .995, u)
                vane(p, c + edge[..., None]*[.092, .081, .067])
                for row, ratio in enumerate((.546, .321)):
                    shape = np.maximum(0, 1-(2*u-1)**4)**.56
                    half = (.067 if primary else .057)*shape
                    overhang = .05+.022*row+.04*np.sin(np.pi*t)+.022*t
                    reach = length*(ratio+.037*np.cos(3.72*j)+.014*np.sin(j))
                    center = root+(reach*u-overhang*(1-u))[..., None]*axis
                    arc = .021+.019*row+.013*shape-.009*v*v-.008*u
                    value = (.138+.028*row+.017*np.cos(3*v)-.029*tip+.012*np.cos(7*j)+.009*np.sin(92*u-8*abs(v)))
                    mantle = value[..., None]*[1, .998, 1.04]+(.049*edge+.078*ease(.96, 1, u))[..., None]
                    vane(center+(half*v)[..., None]*across+arc[..., None]*up, mantle)
                    if row == 0:
                        vane(center-(half*v)[..., None]*across-arc[..., None]*up, mantle*.95+.079)
        return tuple(map(np.concatenate, (pos, color, faces, weights)))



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
        fan = ease(-.43, -.71, pts[:, 2])
        tail = fan > 0
        g = np.clip(pts[tail, 0]/.092, -1, 1)*5.5+5.5
        f = ease(-.58, -.82, pts[tail, 2])
        rectrices = {f'Tail{i}': f*np.maximum(0, 1-abs(g-i)) for i in range(12)}
        skin[tail] = self.pack(dict(Trunk=1-fan[tail], Pygostyle=fan[tail]-f, **rectrices))
        wings = []
        for side, sign in SIDES:
            tris = faces[onwing & (sign*x > 0)]
            idx, inv = np.unique(tris.ravel(), return_inverse=True)
            a, b, c = pts[idx].T
            # Keep the leading coverts on the upper arm. Secondaries
            # overlap the carpus and give way to the long primaries.
            primary = ease(.185, -.235, c+.22*(b-.4*c))
            upper = (1-primary)*ease(.038, .326, c)*ease(-.188, .146, b-.4*c)
            slide = mantle[idx]
            skin[idx] = self.pack({'Humerus'+side: upper*(1-slide), 'SecondaryCoverts'+side: (1-primary-upper)*(1-slide),
                                   'PrimaryCoverts'+side: primary*(1-slide), 'Scapular'+side: slide})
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


def sculpt(blob):
    """Restore the exact welded input for texture-only rebakes or refitting."""
    doc, data = unpack(blob)
    if 'skins' not in doc:
        return blob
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
    idx = header['accessors'][mesh['primitives'][0]['indices']]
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
    # Twin surfaces at each cut. The inside of the wing follows the arm,
    # the flank follows the ribs. They meet the exact same perimeter.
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
        pale = (ease(-.021, -.188, y-.31*z)*ease(.085, .18, abs(x)))[:, None]
        color = [.14, .137, .14]+pale*[.61, .575, .53]
        surface('Flank'+side, flank, unit(soft), color, triangles,
                rig.mantle(p)[0])
        doc['meshes'][-1]['extras'] = dict(source=idx.tolist())
        surface('Lining'+side, p-n*(.021*depth[:, None]), -n, [.365, .35, .336]+pale*.27,
                triangles[:, ::-1], skin[idx])

        feathers, color, quads, weights_ = rig.flight(side, 1 if side == 'L' else -1)
        surface('Flights'+side, feathers, normals(feathers, quads), color, quads, weights_)
        doc['materials'][-1]['doubleSided'] = True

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
    MODEL.write_bytes(bind(MODEL.read_bytes(), meta))
    if '--' in sys.argv:
        import bpy
        from mathutils import Vector
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.gltf(filepath=str(MODEL))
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

"""Cut the sampling sculpt at the rump and build individual tail feathers.

The fan sweeps in a common plane about twelve independent insertions.
Their order along NORMAL is invariant under that rotation. The shafts,
web curvature and both faces fit within the space between adjacent layers.
"""
import numpy as np
from feet import ease, unit

# Frame of the closed tail. The small rotating patch is flush with
# the rump. All twelve shafts start in the plane through TIP.
# At rest this places the projected centerline about 22 degrees below
# horizontal in the two side views, including the perched body pitch.
NORMAL = unit(np.array([0., .935, -.355]))
ALONG = np.array([0., NORMAL[2], -NORMAL[1]])
ACROSS = np.array([1., 0., 0.])
PYGOSTYLE = np.array([0., -.281, -.537])
TIP = np.array([0., -.304, -.586])
LENGTH = .647
ROOT = (TIP-PYGOSTYLE) @ ALONG
MID = (TIP-PYGOSTYLE) @ NORMAL
# The dorsal rim is also the anchoring curve of the contour feathers.
RIM_WIDTH, RIM_HEIGHT = .094, .054
COVER_OFFSET = [.003, .012, .006, .016, .008, .015, .003, .011, .005]


def tail_bones(rig):
    for i in range(12):
        # Stack the central pair above the outer pairs. Each layer
        # uses the same blade, with its own insertion and axis.
        rank = 2*min(i, 11-i)+(i < 6)
        start = TIP+.0371*((i-5.5)/5.5)*ACROSS+.00455*(rank-5.5)*NORMAL
        # Successive shafts lie slightly closer at the tip than they
        # do at the follicles. The axis is straight throughout.
        sine = -.51*(start-TIP) @ NORMAL / LENGTH
        axis = np.sqrt(1-sine*sine)*ALONG+sine*NORMAL
        rig.bone(f'Tail{i}', 'Pygostyle', start, start+LENGTH*axis)
    for i in range(9):
        start = TIP+COVER_OFFSET[i]*ALONG+.061*((i-4)/4)*ACROSS
        rig.bone(f'Covert{i}', 'Pygostyle', start, start+.13*ALONG)


def rump(rig, points, faces):
    """Round off the abdomen directly onto the insertion plane."""
    y, z = points[faces, 1:].mean(axis=1).T
    # Keep the wing seams intact. The ventral cut sweeps forward
    # below them so the tail can pitch down past the belly.
    cut = z < -.594+.388*np.maximum(0, -.265-y)
    edges = np.concatenate([faces[cut][:, [j, (j+1) % 3]] for j in range(3)])
    _, weld = np.unique(points, axis=0, return_inverse=True)
    ids = weld.ravel()[edges]
    _, first, count = np.unique(np.sort(ids, axis=1), axis=0, return_index=True, return_counts=True)
    border = first[count == 1]
    links = {a: (b, i) for (a, b), i in zip(ids[border], edges[border, 0])}
    src = []
    key = next(iter(links))
    while key in links:
        key, i = links.pop(key)
        src.append(int(i))
    assert not links and len(src) == len(border)
    v = points[src].astype(float)
    # Travel clockwise around the posterior cut. Even out irregular
    # spacing over the last few rings before closing on the root plane.
    center = np.array([0, -.312, -.594])
    theta = np.unwrap(np.arctan2((v-center)[:, 1], v[:, 0]))
    assert theta[-1] < theta[0]-6
    uniform = np.arange(len(src))*(-2*np.pi/len(src))
    a = uniform+np.mean(theta-uniform)
    # Only the inner disk moves rigidly with the pygostyle. There is
    # no sleeve projecting over the web or behind the insertion plane.
    origin = TIP-.00013*ALONG
    end = origin+RIM_WIDTH*np.cos(a[:, None])*ACROSS+RIM_HEIGHT*np.sin(a[:, None])*NORMAL
    steps = 6
    u = np.arange(steps+1)[:, None, None]/steps
    p = (1-u)*v+u*end
    p += np.sin(np.pi*u)*np.minimum(np.sin(a[:, None]), 0)*(-.004*NORMAL-.023*ALONG)
    p = np.vstack((p.reshape(-1, 3), origin))
    t = np.repeat(u.ravel(), len(v))
    w = np.r_[t, 1.]
    j = np.arange(len(v)*steps)
    k = j+1-(j % len(v) == len(v)-1)*len(v)
    rim = np.arange(len(v)*steps, len(p)-1)
    f = np.vstack((np.c_[j, k, j+len(v)], np.c_[k, k+len(v), j+len(v)],
                   np.c_[rim, np.roll(rim, -1), np.full(len(rim), len(p)-1)]))
    shade = ease(.19-.52*t, -.29-.49*t, np.tile(np.sin(a), steps+1))
    shade[-len(v):] = 0
    c = [.046, .047, .047]+np.r_[shade, 0.][:, None]*[.80, .745, .68]
    info = {'source': src*(steps+1)+src[:1], 'rings': steps+1}
    return faces[~cut], p, c, f, rig.pack({'Trunk': 1-w, 'Pygostyle': w}), info


def feathers(rig):
    """Closed lenticular shells. The covers dress the top and bottom of
    the common root plane. All positions are in the perched bind frame."""
    origin = rig.joints['Pygostyle'][2]
    xyz, colors, bindings, faces, web, tips, names = [], [], [], [], [], [], []
    # Resolve the narrow roots and rounded tips as well as the rachis.
    rows = 19
    t = (.5-.5*np.cos(np.linspace(0, np.pi, rows)))[:, None]
    s = np.array([[-1., -.76, -.43, -.09, -.038, 0., .038, .09, .43, .76, 1.]])
    cols = s.size
    size = rows*cols
    grid = np.arange(size).reshape(rows, cols)
    a = grid[:-1, :-1].ravel()
    top = np.vstack((np.c_[a, a+1, a+cols], np.c_[a+1, a+cols+1, a+cols]))
    # Bridge both faces around their entire perimeter.
    edge = np.r_[grid[0, :-1], grid[:-1, -1], grid[-1, :0:-1], grid[:0:-1, 0]]
    b = np.roll(edge, -1)
    shell = np.vstack((top, size+top[:, ::-1], np.c_[edge, edge+size, b],
                       np.c_[b, edge+size, b+size]))

    shaft = np.exp(-(s/.043)**2)*(1-.87*t)
    half = .00017+.00018*(1-s*s)+.00032*shaft

    def vane(name, joint, mid, normal, thickness, tint):
        index = len(names)
        names.append(name)
        faces.append(shell+index*2*size)
        bindings.append(rig.pack({joint: np.ones(2*size)}))
        color = (1+.21*shaft-.14*s*s+.094*np.sin(index*2.7))[..., None]*tint
        for side in (1, -1):
            layer = mid+side*thickness[..., None]*normal
            xyz.append(layer.reshape(-1, 3))
            colors.append(color.reshape(-1, 3))
            web.append(np.stack(np.broadcast_arrays(s, t, index), -1).reshape(-1, 3))

    # One template for all twelve. Camber is transverse and zero at
    # s=0, so the shaft follows the straight line between the joints.
    width = .083*(1-.998*(1-t)**6)*np.sqrt(1-.998*t**6.5)
    falloff = 1-.52*t
    camber = -.0037*s*s*falloff
    for i in range(12):
        name = f'Tail{i}'
        _, _, start, end = rig.joints[name]
        normal = np.cross(ACROSS, (end-start)/LENGTH)
        mid = start+t[..., None]*(end-start)+(s*width)[..., None]*ACROSS
        mid += camber[..., None]*normal
        tips.append(i*2*size+size-1-cols//2)
        vane(name, name, mid, normal, half*falloff, [.041, .042, .042])

    # Stagger the upper sockets along the tail. Start the central white
    # under-coverts closer to the rump, with room to slide when fanned.
    upper = [.133, .128, .156, .167, .173, .163, .141, .134, .128]
    for sign, prefix in ((1, 'Upper'), (-1, 'Under')):
        for i in range(9):
            g = (i-4)/4
            length = upper[i] if sign == 1 else .184-.023*g*g
            offset = COVER_OFFSET[i] if sign > 0 else .0006+abs(g)*(.0068+.26*COVER_OFFSET[i])
            d = ROOT+offset+length*t
            x = g*(.061+.003*t)
            if sign > 0:
                width = .029*(1-.814*(1-t)**2.1)
            else:
                width = .032*(1-(.40+.38*abs(g))*(1-t)**3)
            width *= np.sqrt(1-.994*t**6)
            rank = 2*(4-abs(i-4))+(i<4)
            h = MID+sign*(.0301+.00194*rank-(.018+.003*rank)*length*t)
            curl = .00053*(1-s*s)*ease(0, .02, width)
            if abs(g) == 1:
                # Roll the outer margin around the stack.
                roll = (.016 if sign > 0 else .00125)*(.44+.56*ease(0, .08, t))
                curl -= roll*ease(.24, 1, g*s)*(1-.66*t**3)
            if i == 4:
                width *= 1.36
                curl += .0036*(1-s*s)*ease(0, .07, t)*(1-ease(.08, .57, t))
            tint = np.array([.041, .042, .042])
            if sign < 0:
                tint = tint+ease(1.12, .45, abs(g))*np.array([.812, .756, .694])
            mid = origin+(x+s*width)[..., None]*ACROSS+d[..., None]*ALONG
            mid += (h+sign*curl)[..., None]*NORMAL
            vane(prefix+str(i), 'Covert'+str(i), mid, NORMAL, half, tint)

    # Short contour feathers shingle across the upper sockets. The
    # transverse arch continues the rump rim and flattens over the web.
    for i, length in enumerate([.053, .061, .058, .074, .081, .073, .093,
                                .084, .070, .078, .061, .067, .050]):
        g = (i-6)/6
        d = .00014+length*t
        width = (.007+.005*ease(0, .024, d))*np.sqrt(1-.998*t**4)
        x = .065*g+s*width
        arch = RIM_HEIGHT*np.sqrt(1-(x/RIM_WIDTH)**2)
        h = arch+(RIM_HEIGHT-.013*(x/.08)**2-arch)*ease(0, .028, d)
        h += .0019*s-.050*d
        mid = TIP+x[..., None]*ACROSS+d[..., None]*ALONG+h[..., None]*NORMAL
        vane('RumpDown'+str(i), 'Pygostyle', mid, NORMAL, .52*half, [.041, .042, .042])

    info = {'feathers': names, 'verticesPerFeather': 2*size, 'columns': cols, 'tips': tips,
            'normal': NORMAL.tolist(), 'insertion': ROOT, 'midline': MID}
    return (np.vstack(xyz), np.vstack(colors), np.vstack(faces),
            np.vstack(bindings), np.vstack(web), info)

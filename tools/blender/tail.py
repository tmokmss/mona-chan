"""Cut the sampling sculpt at the rump and build individual tail feathers.

The fan sweeps in a common plane about twelve independent insertions.
Their order along NORMAL is invariant under that rotation. The shafts,
web curvature and both faces fit within the space between adjacent layers.
"""
import numpy as np
from feet import ease, unit

NORMAL = unit(np.array([0., .91, -.414]))
ALONG = np.array([0., NORMAL[2], -NORMAL[1]])
ACROSS = np.array([1., 0., 0.])
ROOT = .098
MID = -.028


def rump(rig, points, faces):
    """Close the cut with short rings blending into the pygostyle.

    Weld only for finding the cut loop. Return source indices so the page
    can transport its outer rim through the same perch fit as the flank.
    """
    cut = points[faces, 2].mean(1) < -.594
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
    center = np.array([0, -.317, -.594])
    theta = np.unwrap(np.arctan2((v-center)[:, 1], v[:, 0]))
    assert theta[-1] < theta[0]-6
    uniform = np.arange(len(src))*(-2*np.pi/len(src))
    a = uniform+np.mean(theta-uniform)
    origin = rig.joints['Pygostyle'][2]+ROOT*ALONG+MID*NORMAL
    # A flattened oval meets both rows of coverts out to the sides.
    x = np.cos(a[:, None])
    rim_height = np.sin(a[:, None])*np.sqrt(1+.58*x*x)*(1-.052*x*x)
    end = origin + .123*x*ACROSS + (.003+.065*rim_height-.016*x*x)*NORMAL
    steps = 7
    u = np.arange(steps+1)[:, None, None]/steps
    p = (1-u)*v+u*end
    p += .001*np.sin(np.pi*u)*np.cos(a[:, None])*ACROSS
    p = np.vstack((p.reshape(-1, 3), origin))
    t = np.repeat(u.ravel(), len(v))
    w = np.r_[t, 1.]
    j = np.arange(len(v)*steps)
    k = j+1-(j % len(v) == len(v)-1)*len(v)
    rim = np.arange(len(v)*steps, len(p)-1)
    f = np.vstack((np.c_[j, k, j+len(v)], np.c_[k, k+len(v), j+len(v)],
                   np.c_[rim, np.roll(rim, -1), np.full(len(rim), len(p)-1)]))
    shade = ease(-.35-.38*t, -.77-.18*t, np.tile(np.sin(a), steps+1))
    c = [.041, .042, .042]+np.r_[shade, 0.][:, None]*[.80, .745, .68]
    info = {'source': src*(steps+1)+src[:1], 'rings': steps+1}
    return faces[~cut], p, c, f, rig.pack({'Trunk': 1-w, 'Pygostyle': w}), info


def feathers(rig):
    """Closed lenticular shells. The covers dress the top and bottom of
    the common root plane. All positions are in the perched bind frame."""
    origin = rig.joints['Pygostyle'][2]
    xyz, colors, bindings, faces, web, tips, names = [], [], [], [], [], [], []
    # More stations near the rounded tips, more columns over the rachis.
    rows = 19
    t = np.sin(np.linspace(0, np.pi/2, rows))[:, None]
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

    def vane(name, joint, x, d, h, width, tint, up=1):
        index = len(names)
        names.append(name)
        faces.append(shell+index*2*size)
        bindings.append(rig.pack({joint: np.ones(2*size)}))
        camber = (.00166 if index<12 else .00087)*(1-s*s)*ease(0, .020, width)
        shaft = np.exp(-(s/.043)**2)*(1-.87*t)
        half = .00017+.00018*(1-s*s)
        mid = origin+(x+s*width)[..., None]*ACROSS+d[..., None]*ALONG
        mid += (h+up*camber)[..., None]*NORMAL
        for side in (1, -1):
            relief = .00067 if side == up else .00022
            layer = mid+side*(half+relief*shaft)[..., None]*NORMAL
            xyz.append(layer.reshape(-1, 3))
            color = (1+.21*shaft-.14*s*s+.094*np.sin(index*2.7))[..., None]*tint
            colors.append(color.reshape(-1, 3))
            web.append(np.stack(np.broadcast_arrays(s, t, index), -1).reshape(-1, 3))

    for i in range(12):
        g = (i-5.5)/5.5
        # Central pair above their neighbours. One extra half-step
        # separates the left and right inner vanes at the midline.
        rank = 2*min(i, 11-i)+(i < 6)
        h = MID+.00316*(rank-5.5)
        tip = .616-.130*g**4-.024*np.exp(-(g/.225)**2)
        d = ROOT+.00005+(tip-ROOT-.00005)*t
        # Keep the outer shafts tucked under the central pair. Their
        # shorter tips leave successively narrower steps along the sides.
        x = g*(.076-.014*t)+.007*(np.sign(g)-g)
        width = .055*(1-.188*ease(.08, .91, t))
        width = width*np.sqrt(1-.996*np.maximum(0, (t-.863)/.137)**2)*(1-.11*g*s)
        tips.append(i*2*size+size-1-cols//2)
        vane('Tail'+str(i), 'Tail'+str(i), x, d, h, width, [.041, .042, .042])

    # Upper coverts overlap in a staggered chevron. Let the longer
    # middle feathers run on either side of the central shafts.
    upper = [.156, .119, .186, .212, .144, .234, .164, .132, .166]
    for sign, prefix in ((1, 'Upper'), (-1, 'Under')):
        for i in range(9):
            g = (i-4)/4
            length = upper[i] if sign == 1 else .154-.065*g*g
            d = ROOT+.00005+length*t
            x = g*((.095 if sign == 1 else .089)-.004*t)+.0035*np.sin(3.8*i)*t
            width = (.028+.002*ease(0, .35, t))*np.sqrt(1-.994*np.maximum(0, (t-.485)/.515)**2)
            if abs(i-4) == 1:
                width = np.where(s*g<0, np.minimum(width, .017), width)
            h = MID+sign*(.0208+.00238*(4-abs(i-4)))
            tint = np.array([.041, .042, .042])
            if sign < 0:
                tint = tint+ease(.93, .25, abs(g))*np.array([.812, .756, .694])
            vane(prefix+str(i), 'Pygostyle', x, d, h, width, tint, sign)

    info = {'feathers': names, 'verticesPerFeather': 2*size, 'columns': cols, 'tips': tips,
            'normal': NORMAL.tolist(), 'insertion': ROOT, 'midline': MID}
    return (np.vstack(xyz), np.vstack(colors), np.vstack(faces),
            np.vstack(bindings), np.vstack(web), info)

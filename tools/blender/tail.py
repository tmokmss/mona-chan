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
# The rump closes just before the sockets. The axes are expressed in
# the frontal plane of the pygostyle, with a narrow row of insertions.
PYGOSTYLE = np.array([0., -.259, -.56])
TIP = np.array([0., -.304, -.596])
ROOT = (TIP-PYGOSTYLE) @ ALONG
MID = (TIP-PYGOSTYLE) @ NORMAL
CAP = ROOT-.003
LIP = .087
COVERT = LIP-.003


def tail_bones(rig):
    origin = rig.joints['Pygostyle'][2]
    for i in range(12):
        g = (i-5.5)/5.5
        # The two central shafts lie above their neighbours. Interleave
        # the left and right layers so their inner webs never coincide.
        rank = 2*min(i, 11-i)+(i < 6)
        h = MID+.00236*(rank-5.5)
        tip = .614-.035*g*g-.082*g**4
        start = origin+ROOT*ALONG+.035*g*ACROSS+h*NORMAL
        end = origin+tip*ALONG+(.067*g+.009*(np.sign(g)-g))*ACROSS+h*NORMAL
        rig.bone(f'Tail{i}', 'Pygostyle', start, end)
    for i in range(9):
        start = origin+COVERT*ALONG+.066*((i-4)/4)*ACROSS+MID*NORMAL
        rig.bone(f'Covert{i}', 'Pygostyle', start, start+.15*ALONG)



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
    origin = rig.joints['Pygostyle'][2]+CAP*ALONG+MID*NORMAL
    # A flattened oval meets both rows of coverts out to the sides.
    x = np.cos(a[:, None])
    rim_height = np.sin(a[:, None])*np.sqrt(1+.58*x*x)*(1-.052*x*x)
    # The sockets sit IN the rump. Turn the lip of the feather tract
    # back towards the insertion plane to hide the narrow quills.
    section = .115*x*ACROSS + (.002+.052*rim_height-.008*x*x)*NORMAL
    end = origin + (LIP-CAP)*ALONG + section
    steps = 7
    u = np.arange(steps+1)[:, None, None]/steps
    p = (1-u)*v+u*end
    p += .001*np.sin(np.pi*u)*np.cos(a[:, None])*ACROSS
    p = np.vstack((p.reshape(-1, 3), origin+.921*section, origin))
    t = np.repeat(np.r_[u.ravel(), 1.], len(v))
    w = np.r_[t, 1.]
    j = np.arange(len(v)*(steps+1))
    k = j+1-(j % len(v) == len(v)-1)*len(v)
    rim = np.arange(len(v)*(steps+1), len(p)-1)
    f = np.vstack((np.c_[j, k, j+len(v)], np.c_[k, k+len(v), j+len(v)],
                   np.c_[rim, np.roll(rim, -1), np.full(len(rim), len(p)-1)]))
    shade = ease(-.35-.38*t, -.77-.18*t, np.tile(np.sin(a), steps+2))
    # The pale underside ends at the lip. The recessed socket behind
    # the quills stays in shadow even when seen between open coverts.
    shade[-len(v):] = 0
    c = [.041, .042, .042]+np.r_[shade, 0.][:, None]*[.80, .745, .68]
    info = {'source': src*(steps+2)+src[:1], 'rings': steps+2, 'lip': steps}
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

    def vane(name, joint, span, x, d, h, width, tint, up=1):
        index = len(names)
        names.append(name)
        faces.append(shell+index*2*size)
        bindings.append(rig.pack({joint: np.ones(2*size)}))
        # Let the free, outboard margin turn up over its neighbour.
        # This shallow transverse curl fills the profile of a closed stack.
        outer = s*np.sign(span)
        # Only a shallow curl fits below the central pair's overlap.
        curl = .00152 if index in (4, 6, 15, 24) else .00370
        camber = (.00061*(1-s*s)+curl*ease(.17, 1, outer))*ease(0, .018, width)
        if index >= 12 and abs(span) == 1:
            # Wrap the exposed outer margin around the shaft bundle.
            turn = (.009 if up > 0 else .0066)-.0057*ease(.016, .128, d-COVERT)
            camber = .00061*(1-s*s)-turn*ease(.06, 1, outer)
        # Centre the proximal section exactly on the hinge.
        emerging = ease(0, .08, t)
        camber *= emerging
        if index >= 12 and span == 0:
            # The midline coverts arch over the bundle and flatten
            # towards their tips, filling the saddle below the rump.
            rise = .018 if up > 0 else .012
            camber += rise*(1-s*s)*(.45+.55*ease(0, .08, t))*(1-ease(.19, 1, t))
        shaft = np.exp(-(s/.043)**2)*(1-.87*t)*emerging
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
        name = f'Tail{i}'
        _, _, start, end = rig.joints[name]
        # The shell and its bone share both shaft endpoints. Widen the
        # vane gradually, keeping its inner corner clear of the rump.
        line = (start-origin)+t*(end-start)
        x, d, h = (line @ axis[:, None] for axis in (ACROSS, ALONG, NORMAL))
        width = .056*(1-.17*ease(.12, .91, t))
        width *= .046+.954*ease(0, .338, t)
        width += .017*ease(.18, .364, t)*(1-ease(.38, .91, t))
        width = width*(1-.11*g*s)
        # Leave enough inner web to cover the midline at full spread.
        if i == 6:
            width = np.where(s<0, 1.22*width, width)
        else:
            inside = .0008+.006*ease(.74, .91, t) if i == 5 else .022
            width = np.where(s*g < 0, np.minimum(width, abs(x)+inside), width)
        width *= np.sqrt(1-.996*np.maximum(0, (t-.863)/.137)**2)
        tips.append(i*2*size+size-1-cols//2)
        vane(name, name, g, x, d, h, width, [.041, .042, .042])

    # Upper and lower coverts open in pairs, between the shafts.
    upper = [.156, .172, .199, .212, .219, .228, .174, .147, .165]
    for sign, prefix in ((1, 'Upper'), (-1, 'Under')):
        for i in range(9):
            g = (i-4)/4
            length = upper[i] if sign == 1 else .152-.039*g*g
            d = COVERT+length*t
            x = g*(.066+.027*t)+.0035*np.sin(3.8*i)*t
            width = (.004+.03*ease(0, .29, t))*np.sqrt(1-.994*np.maximum(0, (t-.54)/.46)**2)
            if i == 4:
                width *= 1.42
            rank = 2*(4-abs(i-4))+(i<4)
            drape = .039*length*t+.007*ease(.151, .22, length*t)
            h = MID+sign*(.0218+.00202*rank-drape)
            tint = np.array([.041, .042, .042])
            if sign < 0:
                tint = tint+ease(.93, .25, abs(g))*np.array([.812, .756, .694])
            vane(prefix+str(i), 'Covert'+str(i), g, x, d, h, width, tint, sign)

    info = {'feathers': names, 'verticesPerFeather': 2*size, 'columns': cols, 'tips': tips,
            'normal': NORMAL.tolist(), 'insertion': ROOT, 'midline': MID}
    return (np.vstack(xyz), np.vstack(colors), np.vstack(faces),
            np.vstack(bindings), np.vstack(web), info)

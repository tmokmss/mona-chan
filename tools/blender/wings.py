"""Independent, overlapping remiges and coverts in the folded bind pose.

Ali & Ripley, Handbook of the Birds of India and Pakistan, vol. 10,
p. 125, genus Padda, describe the minute outer primary. Model the nine
large primaries, omitting the reduced tenth. See CLAUDE.md for sources.
The extra three tertials are an art layer (in anatomical counts the
innermost secondaries themselves are commonly called tertials).
"""
import numpy as np
from feet import ease, unit


def shafts(rig, side, sign):
    # Preserve both the order and the bind frames of the existing skeleton.
    for primary in (False, True):
        label, parent = ('Primary', 'Hand') if primary else ('Secondary', 'Ulna')
        _, _, a, b = rig.joints[parent+side]
        for j in range(9):
            t = j/8
            root = a+(b-a)*(.04+t*.81)
            axis = unit(np.array([-sign*(.23+.063*t), -.34-.11*t, -1]))
            length = .657-.141*t if primary else .422+.188*t
            rig.bone(label+str(j)+side, parent+side, root, root+length*axis)


def rows():
    # Span runs from the shoulder to the outermost finger. In a shared
    # chord coordinate the broad inner web slides *over* the next feather.
    for i in range(21):
        u = .075+.043*i
        group = 'Tertial' if i < 3 else 'Secondary' if i < 12 else 'Primary'
        yield group, u, .21, .852+.143*np.sin(u*2.04), .072, .015
    for row, count, start, end, width, height in (
        ('Greater', 16, .149, .795, .084, .027),
        ('Median', 14, .088, .566, .088, .039),
        ('Lesser', 13, .037, .363, .090, .051),
        ('Alula', 3, .122, .377, .058, .063),
        ('Scapular', 7, .022, .412, .088, .064),
    ):
        for i in range(count):
            u = (.802+.046*i if row == 'Alula' else
                 .079+.061*i if row == 'Scapular' else .073+.85*i/(count-1))
            shift = .042*np.cos(3.8*u+.14)+.012*np.sin(i*2.43)
            if row == 'Greater':
                shift += .047*np.sin(3.7*u)-.194*ease(.667, .925, u)
            yield row, u, start+.052*(2*u-1)**2, end+shift, width, height


def wing(rig, side, sign, flank):
    shafts(rig, side, sign)
    # The feather bed follows the ribs. Smooth the radial samples, without
    # transferring the relief of the baked plumage into the new feathers.
    x, y, z = flank.T
    angle = np.arctan2(abs(x), y+.035-.4*z)
    radius = np.hypot(x, y+.035-.4*z)
    az = np.linspace(0, 2.2, 32)
    az_weights = np.exp(-((az[:, None]-angle)/.085)**2)
    zz = np.linspace(-.58, .40, 49)
    z_weights = np.exp(-((zz[:, None]-z)/.032)**2)
    table = (z_weights*radius) @ az_weights.T / (z_weights @ az_weights.T)

    def sample(a, z):
        f = np.clip(a/2.2*31, 0, 30.999)
        g = np.clip((z+.58)/.98*48, 0, 47.999)
        j, i = f.astype(int), g.astype(int)
        f, g = f-j, g-i
        return ((1-f)*((1-g)*table[i, j]+g*table[i+1, j])
                + f*((1-g)*table[i, j+1]+g*table[i+1, j+1]))

    # Centre column is the raised rachis. Round the tips with extra
    # longitudinal samples, keeping a small finite width at both ends.
    t, w = np.meshgrid(np.linspace(0, 1, 21), [-1, -.82, -.42, -.06, 0, .06, .42, .82, 1], indexing='ij')
    t = (1-np.cos(t*np.pi))*.5
    j = np.arange(t.shape[0]-1)[:, None]*t.shape[1]+np.arange(t.shape[1]-1)
    indices = np.stack((j, j+1, j+9, j+1, j+10, j+9), axis=2).reshape(-1, 3)
    if sign < 0:
        indices = indices[:, ::-1]
    arrays, vanes = [], []
    for k, (group, center, base, end, width, height) in enumerate(rows()):
        flight = k < 21
        if group == 'Scapular':
            label = 'Scapular'
        elif group == 'Tertial':
            label = 'Humerus'
        elif group == 'Alula':
            label = 'Hand'
        else:
            label = ('Primary' + str(np.clip(round((center-.591)/.043), 0, 8)) if center >= .5695
                     else 'Secondary' + str(np.clip(round((center-.204)/.043), 0, 8)))
        shape = (.16+.84*ease(0, .31, t)) * np.maximum(.003, 1-t**(5 if flight else 6))**.53
        asym = np.where(w > 0, .66, 1.24) if flight else 1
        u = center+width*w*shape*asym
        v = base+(end-base)*t
        # Shingle pitch, transverse camber and raised central shaft.
        h = height+.065*(u-center)+(.0013*(1-w*w)+.00045*(w == 0))*shape
        z = .365-.945*v
        a = .195+1.745*u+ease(.56, 1, v)*(.365-.67*u)
        r = sample(a, z)+h
        p = np.stack((sign*r*np.sin(a), r*np.cos(a)-.035+.4*z, z), axis=-1)
        # Cream cutting edges and the single white pied marking on Mona's right.
        value = (.125 if flight else .154)+.006*np.sin(k*1.735)+.008*(w == 0)+.004*w
        edge = ease(.61, 1, w) if flight else ease(.8, 1, abs(w))
        shadow = .14*ease(.72, .87, t)*ease(.985, .88, t) if group == 'Greater' else 0
        c = (value*(1-shadow))[..., None]*[1, .993, 1.052]+edge[..., None]*[.016, .016, .018]
        if flight:
            cream = ease(.82, .93, center)*(.2+.27*ease(.17, .97, w))+.39*ease(.96, 1, t)
            c += cream[..., None]*[1, .946, .827]
        if side == 'R':
            # A white secondary covert and its two pied neighbours.
            mark = ((u-.419+.271*(v-.54))/.071)**2+((v-.54)/.148)**2
            c += (.58*ease(1.46, .56, mark))[..., None]*[1, .958, .89]
        coords = np.stack((u, v, h), axis=-1)
        web = np.stack((w, t, np.full_like(t, k)), axis=-1)
        arrays.append((p.reshape(-1, 3), c.reshape(-1, 3), indices+k*t.size,
                       rig.pack({label+side: np.ones(t.size)}), coords.reshape(-1, 3), web.reshape(-1, 3)))
        vanes.append({'row': group, 'span': center, 'shaft': label+side})
    return (*map(np.concatenate, zip(*arrays)), {'vanes': vanes, 'rows': t.shape[0], 'columns': t.shape[1]})

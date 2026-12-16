"""Swept, skinned passerine legs. Units and axes are those of mona.glb.

Keep the approved centre lines and scutes in the bind pose. The sole is
fitted to the elliptic rail before skinning, never clamped during motion.
"""
import numpy as np


def ease(a, b, x):
    t = np.clip((x-a)/(b-a), 0, 1)
    return t*t*(3-2*t)


def mix(a, b, t):
    return a+(b-a)*t


def unit(v):
    return v / np.maximum(1e-12, np.linalg.norm(v, axis=-1, keepdims=True))


def bump(x, w):
    return np.exp(-(x/w)**2)


def scute(u, n):
    phase = u+.083*np.sin(u*1.74)-.29*n*n
    return ease(-.42, .52, n)*(.5+.5*np.cos(2*np.pi*phase))**3


def arc_path(points):
    """Centripetal Catmull-Rom with arc-length sampling."""
    p = np.array([2*points[0]-points[1], *points, 2*points[-1]-points[-2]])
    d = np.sqrt(np.linalg.norm(np.diff(p, axis=0), axis=1))[:, None]
    v = np.diff(p, axis=0)/d
    m = v[1:]+v[:-1]-(p[2:]-p[:-2])/(d[1:]+d[:-1])

    def curve(t):
        u = t*(len(points)-1)
        i = np.minimum(u.astype(int), len(points)-2)
        f = (u-i)[..., None]
        return mix(p[i+1], p[i+2], f*f*(3-2*f)) + d[1+i]*f*(1-f)*((1-f)*m[i]-f*m[i+1])

    t = np.linspace(0, 1, 201)
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(curve(t), axis=0), axis=1))]
    return lambda u: curve(np.interp(u, length/length[-1], t))


def feet(rig, meta):
    points, colors, triangles, weights = [], [], [], []
    contacts, flex = [], {}
    dx, dy, dz = meta['ankleOffset']
    center = np.mean(meta['legRoots'], axis=0)+[0, dy-.014-.144-.031, dz-.003-.008]
    rig.rail = dict(center=center.tolist(), radius=.144, depth=.346, contacts=contacts)

    def wood(z):
        return center[1]+.144*np.sqrt(np.maximum(0, 1-((z-center[2])/.346)**2))

    def rgb(h):
        return ((np.array(list(bytes.fromhex(h)))/255+.055)/1.055)**2.4
    coral, light, nail, sole = map(rgb, ('d8776e', 'ffb6a6', 'f0cbad', 'a7514e'))

    def rings(p, c, bones, cuts, t, width):
        rows, sides = p.shape[:2]
        k = np.arange((rows-1)*sides)
        l = k+1-sides*((k+1) % sides == 0)
        triangles.append(np.stack((k, l, k+sides, l, l+sides, k+sides), axis=1).reshape(-1, 3)
                         + sum(len(part) for part in points))
        points.append(p.reshape(-1, 3))
        colors.append(np.broadcast_to(c, p.shape).reshape(-1, 3))
        # Blend only adjacent segments, keeping the claw itself rigid.
        bands = [np.ones(rows), *(ease(x-width, x+width, t) for x in cuts), np.zeros(rows)]
        weights.append(np.repeat(rig.pack({b: a-z for b, a, z in zip(bones, bands, bands[1:])}), sides, axis=0))

    def sweep(path, steps, paint, bones, cuts, width, toe=False, axis=None, shank=False):
        t = np.linspace(0, 1, steps+1)
        tangent = unit(path(np.minimum(1, t+.001))-path(np.maximum(0, t-.001)))
        side = unit(np.cross(tangent, axis or ([0, 1, 0] if toe else [0, .68, 1])))
        if shank:
            # Parallel to the swept ankle's negative lateral axis. The old
            # cross product changed sign as the shin folded past its guide.
            lateral = np.array([-1., 0., 0.])
            fixed = unit(lateral-(tangent@lateral)[:, None]*tangent)
            side = unit(mix(fixed, side, ease(.41, .56, t)[:, None]))
        up = np.cross(side, tangent)
        a = np.arange(18)[None, :, None]*(np.pi/9)
        w, h, c, offset = paint(t[:, None, None], np.cos(a))
        p = path(t)[:, None]+side[:, None]*(np.sin(a)*w)+up[:, None]*(np.cos(a)*h+offset)
        if toe:
            p[..., 1] = np.maximum(p[..., 1], wood(p[..., 2])+.0003)
        rings(p, c, bones, cuts, t, width)

    for side, sg, E in zip(('R', 'L'), (-1, 1), np.array(meta['legRoots'])):
        F = E+[sg*(dx+.011), dy-.014, dz-.003+.032*sg]
        F[1] = wood(F[2])+.031
        # Fit both legs with equal bone lengths. The rail fixes F, with
        # the two pads at different depths. Project the hock onto the
        # shank sphere and the knee onto the femur/shin intersection.
        hip = rig.hip+[sg*.118*rig.height, 0, 0]
        length = .33*rig.height
        aft = np.array([sg*.171, -.511, .077])
        hock = F+unit(aft-F)*length
        axis = unit(hock-hip)
        d = np.linalg.norm(hock-hip)
        along = (d*d+(.93**2-1.53**2)*length**2)/(2*d)
        pole = np.array([sg*.233, -.029, .352])-hip
        sideway = unit(pole-axis*(axis@pole))
        knee = hip+along*axis+np.sqrt((.93*length)**2-along**2)*sideway
        shin = mix(E, F, .66)+[-sg*.007, .008, -.015]
        femur = rig.bone('Femur'+side, 'Pelvis', hip, knee)
        tibia = rig.bone('Tibiotarsus'+side, femur, knee, hock)
        shank = rig.bone('Tarsus'+side, tibia, hock, F)
        pad = rig.bone('Pad'+side, shank, F, F+[0, -.005, .042])
        # Keep the surface landmarks of the scaly part at the perch.
        heel = mix(E, F, .17)+[sg*.005, 0, -.018]
        ankle = arc_path([mix(E, F, -.42), E, heel, shin, F, F+[sg*.009, -.009, .041]])

        def leg(t):
            # Turn the hidden end back towards the knee. Keep the exposed
            # part of the shank and the original arc-length parameterisation.
            line = mix(knee, hock, (.03+2.57*t)[:, None])
            # Round the hock over several rings instead of doubling back
            # where the two straight segments meet.
            a, b = .332, .405
            u = np.clip((t[:, None]-a)/(b-a), 0, 1)
            start = mix(knee, hock, .03+2.57*a)
            end = mix(hock, F, .055)
            arc = mix(mix(start, hock, u), mix(hock, end, u), u)
            ramp = np.clip((t[:, None]-b)/(.93-b), 0, 1)
            distal = mix(mix(end, F, ramp), ankle(t), ease(.68, .92, t[:, None]))
            return np.where(t[:, None]<a, line, np.where(t[:, None]>b, distal, arc))

        # The thigh ends inside the flank. The shin, not the feather
        # envelope, follows the hock as the foot comes over the wing.
        breech = arc_path([hip, mix(hip, knee, .68), knee])

        def down(t, n):
            width = .061+.022*bump(t-.40, .24)-.046*ease(.55, 1, t)
            color = mix([.19, .166, .15], np.array([.63, .57, .50]), ease(.21, .8, t))
            return width, width, color*(.85+.08*n), 0

        def corrective(rest, extended, paint, raised_paint, steps, bones, cuts, width, axis=None, shank=False):
            sweep(extended, steps, raised_paint, bones, cuts, width, axis=axis, shank=shank)
            lifted = points.pop()
            for channel in (colors, triangles, weights):
                channel.pop()
            sweep(rest, steps, paint, bones, cuts, width, axis=axis)
            return lifted-points[-1]

        sweep(breech, 64, down, [femur], [], .236, axis=[1, 0, 0])
        first = sum(len(part) for part in points)

        def scales(t, n):
            # The tarsus presents a narrow edge to the front. Keep its
            # width, but round out the long sides towards the middle toe
            # and the hallux. Blend back into the hock and the toe fan.
            r = .017+.002*ease(.73, .88, t)+.005*bump(t-.343, .101)+.012*bump(t-.931, .081)
            blade = ease(.29, .49, t)*ease(.945, .835, t)
            # Half-depth at the upper, middle and lower bare shaft.
            # Projected depth/width is about 1.7, 2.0 and 1.84.
            depth = .0305+.0043*ease(.475, .625, t)-.0013*ease(.625, .775, t)
            h = mix(1.10*r, depth, blade)
            w = r*(1+.14*blade*n*n)

            # The overlapping transverse scutes wrap just past the front
            # corners. Leave the flanks and the rear rim smooth.
            u = t*12.5+.13*sg+.08*np.sin(t*10)
            front = ease(.11, .66, n)
            fold, lip = front*scute(u, n)**2, front*scute(u+.18, n)**2
            glow = .32+.20*n+.24*lip+.10*ease(-.70, -1, n)
            c = mix(mix(coral, light, glow), sole, .39*fold)
            rim = .00105*lip-.00086*fold
            tip = ease(1, .945, t)
            return (w+rim)*tip, (h+rim)*tip, c*(.48+.46*ease(.26, .66, t)), 0

        # The proximal skin tucks back under the flank at rest. Unfold
        # it along the shin as the hock comes clear of the belly. Store
        # the small corrective as a shape key, before joint deformation.
        def flexed(t, n):
            w, h, c, _ = scales(t, n)
            # Restore volume at the flexed hock only. The shaft retains
            # its depth and already rounds out with the raised foot.
            fill = 1+.155*ease(.184, .33, t)*ease(.49, .355, t)
            return w*fill, h*fill, c, 0

        # Keep the narrow face aimed forward as each leg splays out.
        leg_delta = corrective(ankle, leg, scales, flexed, 160, [tibia, shank, pad],
                               [.38, .915], .067, axis=[0, .24, 1], shank=True)
        flex[side] = (first, leg_delta)
        t = np.linspace(0, 1, 19)
        a, b = np.meshgrid(np.arange(28)*np.pi/14, t*np.pi)
        sphere = np.stack((-np.cos(a)*np.sin(b), np.cos(b), np.sin(a)*np.sin(b)), axis=2)
        rings(F+[0, 0, .007]+sphere*[.034, .030, .043], mix(coral, light, .2), [pad], [], t, 0)
        # Latitude rings run in the opposite direction to a tube sweep.
        triangles[-1] = triangles[-1][:, ::-1]

        lead = sg > 0
        # Digit I is the opposed hallux. The terminal phalanx carries the nail.
        for digit, x, z, r, joints, claw, bow, cuts in [
            (2, -.065, .212 if lead else .208, .021, [.49, .84], .041, -.022, [.49, .91]),
            (3, .069 if lead else .046, .2624 if lead else .2887, .023, [.31, .59, .83], .044, .004, [.31, .59, .91]),
            (4, .156 if lead else .144, .217 if lead else .209, .021, [.29, .54, .82], .037, .028, [.29, .54, .77, .95]),
            (1, -.058, -.265 if lead else -.247, .023, [.43, .82], .049, -.028, [.82]),
        ]:
            length = np.hypot(x, z)
            end = 1+claw/length

            def knuckles(u):
                return sum(bump(u-j, .082) for j in joints)

            def radius(u):
                return r*(1.09-.35*u+.15*knuckles(u))

            def point(t):
                u = t*end
                v = np.maximum(0, (u-1)/(end-1))
                reach = u+(end-1)*.82*v*(1-v)
                pz = F[2]+reach*z
                px = F[0]+sg*(x*reach+bow*np.sin(np.pi*ease(0, 1, u)))
                base = .78*radius(np.minimum(u, 1))
                y = np.where(u < 1, base+.010*(1-ease(.04, .37, u))+.012*ease(.67, 1, u)
                             +.004*knuckles(u)+.009*bump(u-.23, .18),
                             (base+.012)*(1-v*v)+.003*np.sin(v*np.pi))
                return np.stack((px, wood(pz)+y, pz), axis=-1)

            def toe(t, n):
                u = t*end
                v = ease(.966, 1.013, u)
                fold = scute(u*length/.021, n)*(1-v)
                taper = np.maximum(0, (end-u)/(end-1))
                w = (1-v)*radius(u)*(1-.068*fold)+v*r*.55*taper**.72
                c = mix(mix(coral, light, .355+.22*n), sole, .34*fold+.36*ease(0, -.76, n))
                c = mix(c, nail, v*(.51+.49*ease(1, end, u)))*(.63+.31*ease(0, .74, u)-.35*ease(1, end, u))
                height = w*.98*mix(.80, .88, v)
                return w*mix(.69, .88, v), height, c, height-w*.98

            chain = []
            path = point(np.array([0, *cuts, end])/end)
            path[0] = F
            for i, (a, b) in enumerate(zip(path, path[1:])):
                name = f'Claw{digit}' if i == len(cuts) else f'Toe{digit}_{i+1}'
                chain.append(rig.bone(name+side, chain[-1] if chain else pad, a, b))
            sweep(point, 144, toe, chain, np.array(cuts)/end, .062, True)
            for t in np.linspace(0, 1, 25):
                px, _, pz = point(t)
                v = ease(1, end, t*end)
                contacts.append(dict(x=px, z=pz-center[2], spread=mix(.027, .014, v)**2, weight=mix(.74, .72, v)))
    return (*map(np.concatenate, (points, colors, triangles, weights)), flex)

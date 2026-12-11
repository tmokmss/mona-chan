"""Contours of the folded wings, shared by the sculpt and the texture bake."""
import numpy as np


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t*t*(3 - 2*t)


def wing_layers(points):
    """Distance across and along the two overlapping fans, in body units.
    Follow the curvature of the back around the sides of the breast.
    """
    x, y, z = points.T
    mantle = .265 + .80*z
    across = np.abs(x) + .56*(mantle-y)
    weight = (smooth(.37, .03, z) * smooth(.005, .090, np.abs(x)) *
              smooth(-.22, -.08, y - .38*z))

    def fan(start, centre, curvature):
        offset = across-centre
        curve = curvature*offset**2
        return (z-start-curve)/np.hypot(1, 2*curvature*offset)

    # The vanes converge as they run out past the flanks. Each shaft
    # follows the arch of the wing, the inside group covering the outer.
    along = z+.47
    u = (across - .35*along)/(.080+.045*along)
    scallop = .004*np.cos(2*np.pi*u)
    flights = fan(-.562, .123, 2.66) + scallop
    coverts = fan(-.404, .114, 3.62) + scallop
    vanes = np.cos(2*np.pi*u)*smooth(-.04, .02, flights)*smooth(0, .09, across)
    return weight, flights, coverts, vanes


def paint_wings(points, projected):
    """Register the cream edging, white flash and shadows with the relief.
    A single flash is visible from above and from the bird's right.
    """
    x, y, z = points.T
    # The dorsal seam curves over the tail root as the feathers cross.
    seam = .036*smooth(-.19, -.46, z)*smooth(-.59, -.47, z)
    ax = abs(x-seam)
    weight, flights, coverts, vanes = wing_layers(points)
    def mix(a, b, t):
        return a + (b - a)*t[:, None]

    edge = -.174 + .362*z + .245*z*z
    d = y-edge
    wing = smooth(.49, .16, z)
    side = smooth(.035, .12, abs(x))
    feather = smooth(-.655, -.553, z) * smooth(.038, -.175, z)
    # Darken just under the rolled edges, pick up light on their tops.
    grey = 116 - 6*smooth(.04, -.15, y) + weight*2.7*vanes
    grey += 10*smooth(-.18, -.49, z) - 7*smooth(.17, .05, ax)
    for dist in (flights, coverts):
        grey += weight*(6*np.exp(-((dist-.024)/.026)**2) - 14*np.exp(-((dist+.006)/.012)**2))
    grey -= 9*np.exp(-(ax/.025)**2)*smooth(.09, -.3, z)
    grey -= 8*np.exp(-((d-.036)/.018)**2)*feather
    tones = grey[:, None] + [0, 1, 6]
    # Stagger the two pale rims along the lower edge.
    band = 1-smooth(.009, .036, abs(d))
    rim = (1-smooth(.002, .012, abs(d-.042-.026*(z+.31))))*smooth(-.15, -.34, z)
    band = (band + .38*rim)*feather*side
    tones = mix(tones, [227, 221, 209], band)
    flash = np.hypot((z+.18)/.181, (y-.57*z-.141)/.044)
    tones = mix(tones, [245, 245, 244], (1-smooth(.58, 1.1, flash))*smooth(-.076, -.165, x))
    # Pale narrow tips curve out on either side of the dark rectrices.
    lip = np.hypot((abs(x)-.129)/.082, (z+.624-.98*(abs(x)-.10))/.022)
    tones = mix(tones, [183, 180, 177], (1-smooth(.32, 1.25, lip))*smooth(-.363, -.295, y))
    belly = mix(np.array([[243, 234, 223]]), np.array([[169, 157, 145]]), smooth(-.549, -.265, y))
    underside = mix(belly, tones, smooth(-.084, -.018, d))
    out = mix(projected, underside, wing)
    base = smooth(-.442, -.585, z)*smooth(-.034-.157*z, -.068-.142*z, abs(x))
    black = np.maximum(base*smooth(-.437, -.32, y), smooth(-.589, -.670, z)*smooth(.60*z-.075, .60*z+.002, y))
    black = np.maximum(black, smooth(-.678, -.765, z-.15*np.minimum(1, (ax/.11)**2)))
    tail = 54 - 10*np.exp(-(x/.011)**2) + 4*np.cos(122*x)
    return mix(out, tail[:, None] + [1, 0, 2], black)

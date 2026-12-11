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
    across = np.abs(x) + .65*(mantle-y)
    weight = (smooth(.37, .03, z) * smooth(.014, .100, np.abs(x)) *
              smooth(-.21, -.087, y - .38*z))

    def fan(start, centre, curvature):
        offset = across-centre
        curve = curvature*offset**2
        return (z-start-curve)/np.hypot(1, 2*curvature*offset)

    # The vanes converge as they run out past the flanks. Each shaft
    # follows the arch of the wing, the inside group covering the outer.
    along = z+.47
    u = (across - .39*along)/(.076+.047*along)
    scallop = .005*np.cos(2*np.pi*u)
    flights = fan(-.543, .090, 1.72) + scallop
    coverts = fan(-.350, .116, 2.39) + scallop
    vanes = np.cos(2*np.pi*u) - .22*np.cos(4*np.pi*u)
    vanes *= smooth(-.04, .03, flights)*smooth(.03, .12, across)
    return weight, flights, coverts, vanes


def paint_wings(points, projected):
    """Register the cream edging, white flash and shadows with the relief.
    A single flash is visible from above and from the bird's right.
    """
    x, y, z = points.T
    # The dorsal seam curves over the tail root as the feathers cross.
    seam = .038*smooth(-.20, -.51, z)*smooth(-.65, -.55, z)
    ax = abs(x-seam)
    weight, flights, coverts, vanes = wing_layers(points)
    def mix(a, b, t):
        return a + (b - a)*t[:, None]

    edge = -.177 + .350*z + .241*z*z
    d = y-edge
    wing = smooth(.49, .16, z)
    side = smooth(.035, .12, abs(x))
    feather = smooth(-.655, -.553, z) * smooth(.038, -.175, z)
    # Darken just under the rolled edges, pick up light on their tops.
    grey = 112 - 5*smooth(.04, -.15, y) + weight*3.6*vanes
    grey += 16*smooth(-.16, -.50, z) - 5*smooth(.17, .05, ax)
    for dist in (flights, coverts):
        grey += weight*(8*np.exp(-((dist-.020)/.019)**2) - 13*np.exp(-((dist+.006)/.013)**2))
    grey -= 16*np.exp(-(ax/.022)**2)*smooth(.15, -.37, z)
    grey -= 8*np.exp(-((d-.036)/.018)**2)*feather
    tones = grey[:, None] + [0, 1, 6]
    # Stagger the two pale rims along the lower edge.
    band = 1-smooth(.007, .040, abs(d))
    rim = (1-smooth(.003, .015, abs(d-.043-.054*(z+.27))))*smooth(-.15, -.34, z)
    band = (band + .55*rim)*feather*side
    tones = mix(tones, [227, 221, 209], band)
    flash = np.hypot((z+.202)/.177, (y-.54*z-.141)/.055)
    tones = mix(tones, [245, 245, 244], (1-smooth(.57, 1.02, flash))*smooth(-.076, -.165, x))
    # Pale narrow tips curve out on either side of the dark rectrices.
    lip = np.hypot((abs(x)-.129)/.082, (z+.620-.91*(abs(x)-.10))/.022)
    tones = mix(tones, [205, 201, 198], (1-smooth(.32, 1.25, lip))*smooth(-.363, -.295, y))
    belly = mix(np.array([[243, 234, 223]]), np.array([[169, 157, 145]]), smooth(-.549, -.265, y))
    underside = mix(belly, tones, smooth(-.084, -.018, d))
    out = mix(projected, underside, wing)
    base = smooth(-.376, -.515, z)*smooth(.005-.147*z, -.047-.136*z, ax)
    black = np.maximum(base*smooth(-.44, -.322, y), smooth(-.574, -.629, z)*smooth(.60*z-.075, .60*z+.002, y))
    black = np.maximum(black, smooth(-.662, -.740, z-.116*np.minimum(1, (ax/.11)**2)))
    tail = 54 - 10*np.exp(-(x/.011)**2) + 4*np.cos(122*x)
    return mix(out, tail[:, None] + [1, 0, 2], black)

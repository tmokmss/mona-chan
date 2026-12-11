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
    flights = fan(-.527, .128, 2.64)
    coverts = fan(-.396, .103, 3.55)
    along = z+.47
    u = (across - .35*along)/(.080+.045*along)
    vanes = np.cos(2*np.pi*u)*smooth(-.04, .02, flights)*smooth(0, .09, across)
    return weight, flights, coverts, vanes


def paint_wings(points, projected):
    """Register the cream edging, white flash and shadows with the relief.
    A single flash is visible from above and from the bird's right.
    """
    x, y, z = points.T
    ax = abs(x)
    weight, flights, coverts, vanes = wing_layers(points)
    def mix(a, b, t):
        return a + (b - a)*t[:, None]

    edge = -.194 + .34*z + .28*z*z
    d = y-edge
    wing = smooth(.49, .16, z)
    side = smooth(.03, .15, ax)
    feather = smooth(-.63, -.53, z) * smooth(.06, -.20, z)
    # Darken just under the rolled edges, pick up light on their tops.
    grey = 110 + 6*smooth(.06, -.24, y) + weight*1.7*vanes
    for dist in (flights, coverts):
        grey += weight*(6*np.exp(-((dist-.024)/.026)**2) - 14*np.exp(-((dist+.006)/.012)**2))
    grey -= 11*np.exp(-(x/.026)**2)*smooth(.09, -.3, z)
    grey -= 21*np.exp(-((d-.036)/.018)**2)*feather
    tones = grey[:, None] + [0, 1, 6]
    band = (1-smooth(.007, .022, abs(d)))*feather*side
    tones = mix(tones, [239, 233, 220], band)
    flash = np.hypot((z+.222)/.18, (y-.53*z-.139)/.046)
    tones = mix(tones, [245, 245, 244], (1-smooth(.49, 1.18, flash))*smooth(-.1, -.18, x))
    # Pale narrow tips curve out on either side of the dark rectrices.
    lip = np.hypot((ax-.10)/.057, (z+.549-1.11*(ax-.10))/.014)
    tones = mix(tones, [224, 219, 208], (1-smooth(.32, 1.25, lip))*smooth(-.36, -.31, y))
    belly = mix(np.array([[231, 222, 210]]), np.array([[182, 169, 156]]), smooth(-.49, -.25, y))
    underside = mix(belly, tones, smooth(-.066, -.019, d))
    out = mix(projected, underside, wing)
    base = smooth(-.348, -.546, z)*smooth(-.015-.16*z, -.049-.14*z, ax)
    black = np.maximum(base*smooth(-.46, -.33, y), smooth(-.505, -.592, z)*smooth(.60*z-.04, .60*z+.024, y))
    black = np.maximum(black, smooth(-.715, -.808, z-.15*np.minimum(1, (ax/.11)**2)))
    tail = 43 - 9*np.exp(-(x/.011)**2) + 4*np.cos(122*x)
    return mix(out, tail[:, None] + [1, 0, 2], black)

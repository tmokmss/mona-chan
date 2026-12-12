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
    u = (across - .39*along)/(.086+.056*along)
    scallop = .005*np.cos(2*np.pi*u)
    flights = fan(-.512, .082, 1.77) + scallop
    coverts = fan(-.339, .103, 2.87) + scallop
    upper = fan(-.216, .123, 3.25) + .75*scallop
    vanes = np.cos(2*np.pi*u) - .22*np.cos(4*np.pi*u)
    vanes *= smooth(-.04, .03, flights)*smooth(.03, .12, across)
    return weight, flights, coverts, upper, vanes


def paint_wings(points, projected):
    """Register the cream edging, white flash and shadows with the relief.
    A single flash is visible from above and from the bird's right.
    """
    x, y, z = points.T
    # The dorsal seam curves over the tail root as the feathers cross.
    seam = .027*smooth(-.18, -.46, z)*smooth(-.586, -.462, z)
    ax = abs(x-seam)
    weight, flights, coverts, upper, vanes = wing_layers(points)
    def mix(a, b, t):
        return a + (b - a)*t[:, None]

    edge = -.177 + .341*z + .104*z*z
    d = y-edge
    wing = smooth(.49, .16, z)
    side = smooth(.035, .12, abs(x))
    feather = smooth(-.623, -.569, z) * smooth(.031, -.189, z)
    # Darken just under the rolled edges, pick up light on their tops.
    grey = 112 - 5*smooth(.04, -.15, y) + weight*3.6*vanes
    grey += 18*smooth(-.16, -.50, z) - 5*smooth(.17, .05, ax)
    for dist, intensity in ((flights, 1), (coverts, .93), (upper, .43)):
        grey += intensity*weight*(8*np.exp(-((dist-.020)/.019)**2) - 13*np.exp(-((dist+.006)/.013)**2))
    grey -= 14*np.exp(-(ax/.017)**2)*smooth(.15, -.37, z)
    grey -= 8*np.exp(-((d-.036)/.018)**2)*feather
    tones = grey[:, None] + [0, 1, 6]
    # Stagger the two pale rims along the lower edge.
    band = 1-smooth(.004, .035, abs(d))
    rim = (1-smooth(.003, .015, abs(d-.043-.054*(z+.27))))*smooth(-.15, -.34, z)
    band = (band + .48*rim)*feather*side
    tones = mix(tones, [227, 221, 209], band)
    flash = np.hypot((z+.202)/.165, (y-.60*z-.163)/.045)
    tones = mix(tones, [245, 245, 244], (1-smooth(.57, 1.02, flash))*smooth(-.076, -.165, x))
    # Pale narrow tips curve out on either side of the dark rectrices.
    # Upturned edges on the last two folded feathers, following
    # the outside of the fan as the wing narrows over the rump.
    tip = y+.361-.96*(abs(x)-.119)
    lip = smooth(-.31,-.52,z)*smooth(.226,.146,abs(x))
    edge = 1-smooth(.005,.022,abs(tip))
    inner = 1-smooth(.002,.015,abs(tip-.042))
    tones = mix(tones, [239,234,222], lip*np.maximum(edge,.64*inner))
    belly = mix(np.array([[243, 234, 223]]), np.array([[169, 157, 145]]), smooth(-.549, -.265, y))
    underside = mix(belly, tones, smooth(-.084, -.018, d))
    out = mix(projected, underside, wing)
    base = smooth(-.382, -.557, z)*smooth(-.163-.470*z, -.188-.455*z, ax)
    black = np.maximum(base*smooth(-.46, -.350, y), smooth(-.590, -.633, z)*smooth(.60*z-.075, .60*z+.002, y))
    black = np.maximum(black, smooth(-.662, -.740, z-.116*np.minimum(1, (ax/.11)**2)))
    tail = 54 - 10*np.exp(-(x/.011)**2) + 4*np.cos(122*x)
    return mix(out, tail[:, None] + [1, 0, 2], black)

"""README figure: the same timescales in Euclidean and in memory coordinates
(assets/correlationadam_intuition.png, 2400 x 1000 px).

Left: the unit disk of contractions with radius sigma = ||W||_2. The rings of the timescales tau = 10, 10^2, 10^3
crowd against the wall ||W||_2 = 1 (drawn at schematic radii 0.80, 0.90, 0.95; the true values sigma = 1 - 1/tau
are 0.9, 0.99, 0.999), and a step of fixed Euclidean size taken from the tau = 10 ring crosses every ring, leaves
the disk and has to be projected back. Right: the matrix ball drawn with radius mu = artanh(sigma), the distance from
0 in its invariant metric. The rings sit at mu = 1/2 log(2 tau - 1) = 1.47, 2.65, 3.80, nearly evenly spaced, the
wall is infinitely far away, and three geodesic steps of the same length delta = 1/2 log 10 go from ring to ring and
beyond: a step of length delta changes every timescale by at most a factor e^(2 delta) = 10.
Same palette and fonts as figures/readme_overview.py; coordinates are points of an 8 in x 3.33 in canvas.
The text layout is tuned for Arial Narrow; without it matplotlib falls back to Arial or DejaVu Sans,
which are wider, and the script prints any labels that then overlap.

    python figures/readme_intuition.py            # writes assets/correlationadam_intuition.png
"""
import itertools
import os

import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch

mpl.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial Narrow', 'Arial', 'DejaVu Sans'],
    'mathtext.fontset': 'stix',
})
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'assets', 'correlationadam_intuition.png')
W, H = 576.0, 240.0                   # points: 8 in x 3.33 in, 2400 x 1000 px at 300 dpi
DPI = 300

C = {   # border, title and fill of a panel (the palette of the overview figure)
    'green': dict(edge='#2c9e5c', title='#1d7a43', fill='#eef8f2'),
    'gray':  dict(edge='#8f99a4', title='#3f4954', fill='#f4f5f7'),
}
INK, SUB = '#1b1f24', '#5b6570'
WALL, DISK = '#1d4fae', '#ffffff'
RINGS = ['#93b8ef', '#4f86de', '#2457b8']         # timescales tau = 10, 10^2, 10^3
STEP = '#1d8a4c'                                  # geodesic steps
RED, BACK = '#d43a3a', '#5b6570'
TS, SS, LS, BS = 13.5, 10.5, 11.0, 10.5            # title, subtitle, label, caption (pt)

fig = plt.figure(figsize=(W / 72, H / 72), dpi=DPI)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect('equal'); ax.axis('off')
REND = fig.canvas.get_renderer()
TEXTS, PANELS = [], []


def txt(x, y, s, size=BS, color=INK, ha='center', va='baseline', weight='normal', z=6, **kw):
    t = ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, fontweight=weight, zorder=z, **kw)
    TEXTS.append(t)
    return t


def arrow(p, q, col, lw=1.4, ms=10, z=7, conn='arc3,rad=0', ls='-', head=(0.55, 0.3)):
    style = mpl.patches.ArrowStyle('-|>', head_length=head[0], head_width=head[1])
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, color=col, lw=lw, zorder=z,
                                 connectionstyle=conn, shrinkA=0, shrinkB=0, linestyle=ls, capstyle='butt',
                                 joinstyle='miter'))


def panel(x, y, w, h, col, title, sub):
    c = C[col]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=6', facecolor=c['fill'],
                                edgecolor=c['edge'], lw=1.2, zorder=1))
    PANELS.append((x, y, w, h))
    txt(x + 9.0, y + h - 19.0, title, size=TS, color=c['title'], ha='left', weight='bold')
    txt(x + 9.0, y + h - 34.0, sub, size=SS, color=SUB, ha='left')


def polar(c, r, deg):
    a = np.deg2rad(deg)
    return c[0] + r * np.cos(a), c[1] + r * np.sin(a)


def dot(p, col=INK, r=2.2, z=8, **kw):
    ax.add_patch(Circle(p, r, color=col, zorder=z, **kw))


def line(p, q, col, lw=0.7, z=6, **kw):
    ax.plot([p[0], q[0]], [p[1], q[1]], color=col, lw=lw, zorder=z, solid_capstyle='butt', **kw)


PY, PH = 6.0, 228.0                   # panels: bottom and height
PW_ = 246.0
LX, RX = 6.0, W - 6.0 - PW_           # left edges of the two panels
R = 74.0                              # radius of both disks
CY = PY + 104.0                       # height of the disk centers
CAP_Y = PY + 11.0                     # caption baseline, the same in both panels
TAUS = (10.0, 100.0, 1000.0)
TLAB = ('$\\tau=10$', '$\\tau=10^2$', '$\\tau=10^3$')

# ====================================================================================== left: Euclidean coordinates
panel(LX, PY, PW_, PH, 'gray', 'Euclidean coordinates', '(the unit disk, radius $\\sigma=\\Vert W\\Vert_2$)')
cl = (LX + 114.0, CY)
SIG = (0.80, 0.90, 0.95)                                   # schematic radii of the three rings
ax.add_patch(Circle(cl, R, facecolor=DISK, edgecolor='none', zorder=2))
for s_, col in zip(SIG, RINGS):
    ax.add_patch(Circle(cl, R * s_, fill=False, edgecolor=col, lw=1.2, zorder=3))
ax.add_patch(Circle(cl, R, fill=False, edgecolor=WALL, lw=2.2, zorder=4))         # the wall
dot(cl, r=1.7)
for k, (s_, col, lab) in enumerate(zip(SIG, RINGS, TLAB)):      # ring labels on the right, with leaders
    p_ring = polar(cl, R * s_, -20.0 - 12.0 * k)
    yl = CY - 22.0 - 15.0 * k
    xl = cl[0] + R + 12.0
    line(p_ring, (xl - 2.5, yl + 3.5), col, lw=0.8)
    dot(p_ring, col=col, r=1.4, z=7)
    txt(xl, yl, lab, size=LS, ha='left')
pw = polar(cl, R, 226.0)                                          # the wall
line(pw, (LX + 52.0, PY + 41.0), WALL)
txt(LX + 9.0, PY + 29.0, 'wall $\\Vert W\\Vert_2=1$', size=LS, color=WALL, ha='left')
ANG = 45.0                                                        # a fixed-size step from the tau = 10 ring
p0, p1, pp = polar(cl, R * SIG[0], ANG), polar(cl, R * 1.25, ANG), polar(cl, R, ANG)
arrow(p0, p1, RED, lw=1.7, ms=10)
dot(p0)
for sgn in (1, -1):
    line((p1[0] - 3.4, p1[1] - 3.4 * sgn), (p1[0] + 3.4, p1[1] + 3.4 * sgn), RED, lw=1.9, z=9)
arrow((p1[0] + 3.0, p1[1] - 4.5), (pp[0] + 3.2, pp[1] - 1.6), BACK, lw=1.1, ms=8, ls=(0, (2.4, 1.6)),
      conn='arc3,rad=-0.55')
ax.add_patch(Circle(pp, 2.2, facecolor='#ffffff', edgecolor=BACK, lw=1.0, zorder=8))
txt(LX + 182.0, CY + 39.0, 'projected back', size=10.0, color=BACK, ha='left')
txt(LX + PW_ / 2, CAP_Y, 'timescales crowd at the wall; a fixed step overshoots it', size=BS)

# ====================================================================================== right: memory coordinates
panel(RX, PY, PW_, PH, 'green', 'Memory coordinates', '(the matrix ball, radius $\\mu=\\mathrm{artanh}\\,\\sigma$)')
cr = (RX + 98.0, CY)
MU = np.array([0.5 * np.log(2 * t - 1) for t in TAUS])          # 1.47, 2.65, 3.80
DELTA = 0.5 * np.log(10.0)                                       # e^(2 delta) = 10: one decade of tau per step
mus = MU[0] + DELTA * np.arange(4)                               # tau = 10 -> 10^2 -> 10^3 -> 10^4 (approximately)
SC = 0.90 * R / mus[-1]
ax.add_patch(Circle(cr, R, facecolor=DISK, edgecolor='none', zorder=2))
ax.add_patch(Circle(cr, R, fill=False, edgecolor=WALL, lw=1.5, ls=(0, (4.2, 2.8)), zorder=4))   # wall at infinity
for m_, col in zip(MU, RINGS):
    ax.add_patch(Circle(cr, SC * m_, fill=False, edgecolor=col, lw=1.2, zorder=3))
dot(cr, r=1.7)
for m_, lab in zip(MU, TLAB):                                    # ring labels sit on their rings
    p = polar(cr, SC * m_, 262.0)
    txt(p[0], p[1] - 3.4, lab, size=10.5, z=7, bbox=dict(boxstyle='round,pad=0.08', fc=DISK, ec='none'))
ANG = 36.0
pts = [polar(cr, SC * m_, ANG) for m_ in mus]
u = np.array([np.cos(np.deg2rad(ANG)), np.sin(np.deg2rad(ANG))])
for a, b in zip(pts[:-1], pts[1:]):
    arrow(a, tuple(np.array(b) - 1.6 * u), STEP, lw=1.7, ms=8)
for p in pts:
    dot(p, col=STEP, r=1.9)
for k in range(3):
    mid = polar(cr, SC * (mus[k] + mus[k + 1]) / 2, ANG)
    off = polar((0, 0), 8.0, ANG + 90.0)
    txt(mid[0] + off[0], mid[1] + off[1] - 3.4, '$\\delta$', size=LS, color=STEP, z=9)
pw = polar(cr, R, -32.0)                                          # the wall
line(pw, (RX + 173.0, PY + 63.0), WALL)
txt(RX + 175.0, PY + 59.0, '$\\Vert W\\Vert_2=1$ is', size=LS, color=WALL, ha='left')
txt(RX + 175.0, PY + 46.5, 'infinitely far', size=LS, color=WALL, ha='left')
txt(RX + PW_ / 2, CAP_Y, 'each step changes every $\\tau$ by at most a factor $e^{2\\delta}$', size=BS)

# ====================================================================================== the map between the panels
xa0, xa1 = LX + PW_ + 6.0, RX - 6.0
arrow((xa0, CY), (xa1, CY), INK, lw=1.6, ms=11)
txt((xa0 + xa1) / 2, CY + 7.0, '$\\mu_i=\\mathrm{artanh}\\,\\sigma_i$', size=LS)
txt((xa0 + xa1) / 2, CY - 15.0, "(Fisher's $z$)", size=SS, color=SUB)


def qa():
    """Print labels that leave the canvas, straddle a panel border or overlap another label."""
    fig.canvas.draw()
    k = DPI / 72.0
    boxes = []
    for t in TEXTS:
        bb = t.get_window_extent(renderer=REND)
        boxes.append((t.get_text(), bb))
        if bb.x0 < 0 or bb.y0 < 0 or bb.x1 > W * k or bb.y1 > H * k:
            print('outside the canvas:', t.get_text())
        for (x, y, w, h) in PANELS:
            inside = (bb.x0 >= (x + 3) * k and bb.x1 <= (x + w - 3) * k
                      and bb.y0 >= (y + 3) * k and bb.y1 <= (y + h - 3) * k)
            apart = bb.x1 <= x * k or bb.x0 >= (x + w) * k or bb.y1 <= y * k or bb.y0 >= (y + h) * k
            if not (inside or apart):
                print('crosses a panel border:', t.get_text())
    for (s1, b1), (s2, b2) in itertools.combinations(boxes, 2):
        if b1.overlaps(b2):
            print('overlap:', repr(s1), '|', repr(s2))


qa()
fig.savefig(OUT, dpi=DPI, metadata={'Software': None})
print('saved', os.path.relpath(OUT, ROOT))

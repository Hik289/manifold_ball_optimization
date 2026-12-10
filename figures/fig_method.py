"""Figure 1: one CorrelationAdam iteration on a contractive weight (vector PDF with live text).

Top row: the update of Algorithm 1 (chart gradient, moments in the Moebius frame, geodesic step at the
origin, Moebius addition). Bottom row: the geometry that the update follows (the ball of whitened
cross-correlations and its memory coordinates), the Moebius frame that carries the momentum, and the
guarantees of one step. Coordinates are in points of the printed figure (6.75 in wide).
Run:  python figures/fig_method.py  (writes figures/out/fig_method.pdf and .png)
"""
import numpy as np
from paths import output_path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, FancyArrowPatch, Arc

mpl.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial Narrow', 'Arial', 'DejaVu Sans'],
    'mathtext.fontset': 'stix', 'pdf.fonttype': 42, 'svg.fonttype': 'none',
})
W, H = 486.0, 212.0          # points (6.75 in x 2.94 in)

C = {   # border, title, panel fill, inner box fill, tile dark/mid/light
    'blue':   dict(edge='#2c6fd6', title='#1d4fae', fill='#f1f6fe', box='#ffffff', d='#3f86e4', m='#7fb0ef', l='#c3dbf8'),
    'orange': dict(edge='#e2801e', title='#b65e09', fill='#fff6ec', box='#ffffff', d='#ee8a2a', m='#f6b26b', l='#fcdcb6'),
    'green':  dict(edge='#2c9e5c', title='#1d7a43', fill='#eff9f3', box='#ffffff', d='#33a866', m='#79cb9a', l='#c4ead3'),
    'purple': dict(edge='#8a4fd0', title='#6a2fb0', fill='#f7f1fd', box='#ffffff', d='#9b62dd', m='#bf9aea', l='#e3d3f7'),
    'gray':   dict(edge='#8f99a4', title='#3f4954', fill='#f5f6f8', box='#ffffff', d='#8c96a0', m='#b8c0c8', l='#dfe3e7'),
}
INK = '#1b1f24'
SUB = '#5b6570'
BALL_EDGE, BALL_FILL, RING = '#1d4fae', '#eef4fd', '#8fb3e8'

fig = plt.figure(figsize=(W / 72, H / 72))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect('equal'); ax.axis('off')
R = fig.canvas.get_renderer()


def rbox(x, y, w, h, edge, fill, lw=0.9, r=3.5, ls='-', z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', facecolor=fill,
                                edgecolor=edge, lw=lw, ls=ls, zorder=z))


def txt(x, y, s, size=6.6, color=INK, ha='center', va='center', weight='normal', z=6, **kw):
    return ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, fontweight=weight, zorder=z, **kw)


def width_pt(t):
    bb = t.get_window_extent(renderer=R)
    return bb.width * 72 / fig.dpi


def fit_size(strings, maxw, start):
    """Largest font size <= start at which every string is at most maxw points wide."""
    widest = 0.0
    for s_ in strings:
        t = txt(-500, -500, s_, size=10.0)
        widest = max(widest, width_pt(t)); t.remove()
    return min(start, 10.0 * maxw / widest)


def panel(x, y, w, h, col, title, badge=None, second=None):
    """Rounded panel with a bold colored title, an optional step badge and a gray second line."""
    c = C[col]
    rbox(x, y, w, h, c['edge'], c['fill'], lw=1.0, r=4)
    tx = x + 5
    if badge is not None:
        ax.add_patch(Circle((x + 9.2, y + h - 8.6), 4.7, facecolor=c['edge'], edgecolor='none', zorder=5))
        txt(x + 9.2, y + h - 8.7, badge, size=6.6, color='white', weight='bold')
        tx = x + 16.8
    txt(tx, y + h - 8.4, title, size=8.4, color=c['title'], ha='left', weight='bold')
    if second:
        txt(x + 5, y + h - 17.6, second, size=fit_size([second], w - 9, 6.1), color=SUB, ha='left')


def tile(x, y, w, h, rows, cols, col, label=None, shape=None, pat=0, lsize=6.9, ldy=4.8):
    """Matrix tile: a grid of shaded cells with an optional label above and a shape below."""
    c = C[col]
    shades = [c['d'], c['m'], c['l']]
    dx, dy = w / cols, h / rows
    for i in range(rows):
        for j in range(cols):
            k = (2 * i + j + pat + (i * j) % 2) % 3
            ax.add_patch(Rectangle((x + j * dx, y + h - (i + 1) * dy), dx, dy, facecolor=shades[k],
                                   edgecolor='white', lw=0.45, zorder=3))
    ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor=c['edge'], lw=0.7, zorder=4))
    if label:
        txt(x + w / 2, y + h + ldy, label, size=lsize)
    if shape:
        txt(x + w / 2, y - 4.0, shape, size=5.8, color=SUB)


def arrow(p, q, col='#2c6fd6', lw=1.3, ms=7, z=7, conn='arc3,rad=0', ls='-'):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=ms, color=col, lw=lw, zorder=z,
                                 connectionstyle=conn, shrinkA=0, shrinkB=0, linestyle=ls))


def formula_box(x, y, w, h, col, rows, size=6.7, gap=None):
    c = C[col]
    size = fit_size(rows, w - 5, size)
    rbox(x, y, w, h, c['edge'], c['box'], lw=0.6, r=2.5, z=2)
    n = len(rows)
    gap = gap or h / (n + 0.3)
    top = y + h / 2 + gap * (n - 1) / 2
    for k, s in enumerate(rows):
        txt(x + w / 2, top - k * gap, s, size=size)


def ball(cx, cy, r, rings=(0.45, 0.72, 0.88), fill=BALL_FILL):
    ax.add_patch(Circle((cx, cy), r, facecolor=fill, edgecolor=BALL_EDGE, lw=1.0, zorder=3))
    for rr in rings:
        ax.add_patch(Circle((cx, cy), r * rr, fill=False, edgecolor=RING, lw=0.5, ls=(0, (2, 1.5)), zorder=3))


def dot(p, col=INK, r=1.35):
    ax.add_patch(Circle(p, r, color=col, zorder=8))


# ================================================================== top row: the update
TY, TH = 104.0, 104.0
PW = [84.0, 94.0, 100.0, 76.0, 92.0]          # card widths; gaps of 7 pt, right edge at 480
PX = [6.0 + sum(PW[:k]) + 7.0 * k for k in range(5)]
TILE_Y = TY + 48.0            # bottom of the tiles in the top row
BOX = (TY + 4.0, 35.0)        # formula boxes: y and height

# panel 0: the contractive weight and its square-root factors
x, w = PX[0], PW[0]
panel(x, TY, w, TH, 'blue', 'Contractive weight', second='current iterate, $\\Vert\\hat W_t\\Vert_2<1$')
tile(x + 6, TILE_Y, 21, 24, 6, 5, 'blue', '$\\hat W_t$', '$m\\times n$')
txt(x + 36.0, TILE_Y + 17.5, 'SVD', size=6.0, color=SUB)
arrow((x + 29.5, TILE_Y + 12), (x + 42.5, TILE_Y + 12), col=C['green']['edge'], lw=0.9, ms=5)
tile(x + 46, TILE_Y + 4, 16, 16, 4, 4, 'green', '$P_t^{1/2}$', '$m\\times m$', pat=1, lsize=6.4)
tile(x + 67, TILE_Y + 6, 13, 13, 3, 3, 'green', '$Q_t^{1/2}$', '$n\\times n$', pat=2, lsize=6.4)
formula_box(x + 4, BOX[0], w - 8, BOX[1], 'blue', [
    '$\\hat W_t=W_t/\\rho$',
    '$P_t=I-\\hat W_t\\hat W_t^{\\top}$',
    '$Q_t=I-\\hat W_t^{\\top}\\hat W_t$'], size=6.5)

# panel 1: chart gradient
x, w = PX[1], PW[1]
panel(x, TY, w, TH, 'orange', 'Chart gradient', badge='1', second='Algorithm 1, lines 3–4')
mid = TILE_Y + 12
tile(x + 4, mid - 7, 14, 14, 4, 4, 'green', '$P_t^{1/2}$', None, pat=1, lsize=6.3)
txt(x + 22.0, mid, '$\\times$', size=8)
tile(x + 26, TILE_Y, 20, 24, 6, 5, 'orange', '$G_t$', '$m\\times n$')
txt(x + 50.0, mid, '$\\times$', size=8)
tile(x + 54, mid - 5.5, 11, 11, 3, 3, 'green', '$Q_t^{1/2}$', None, pat=2, lsize=6.3, ldy=4.6)
txt(x + 70.0, mid, '$=$', size=8)
tile(x + 75, TILE_Y, 14, 24, 6, 4, 'orange', '$\\xi_t$', '$m\\times n$', pat=1)
formula_box(x + 4, BOX[0], w - 8, BOX[1], 'orange', [
    '$\\xi_t=\\rho\\,P_t^{1/2}\\,G_t\\,Q_t^{1/2}$',
    '$\\Vert\\xi_t\\Vert_F=\\Vert\\mathrm{grad}\\,f(\\hat W_t)\\Vert_{\\hat W_t}$',
    'shrinks $G_t$ near the wall'], size=6.5)

# panel 2: moments in the Moebius frame
x, w = PX[2], PW[2]
panel(x, TY, w, TH, 'blue', 'Möbius-frame moments', badge='2', second='Algorithm 1, lines 5–7')
tile(x + 8, TILE_Y, 14, 24, 6, 4, 'blue', '$m_{t-1}$', None, lsize=6.3)
txt(x + 27.0, mid, '$+$', size=8)
tile(x + 32, TILE_Y, 14, 24, 6, 4, 'orange', '$\\xi_t$', None, pat=1, lsize=6.3)
txt(x + 51.0, mid, '$\\to$', size=8)
tile(x + 56, TILE_Y, 14, 24, 6, 4, 'blue', '$m_t$', None, pat=2, lsize=6.3)
txt(x + 78.0, mid, '$,$', size=8)
tile(x + 85, mid - 4.5, 9, 9, 1, 1, 'blue', '$v_t$', 'scalar', lsize=6.3)
formula_box(x + 4, BOX[0], w - 8, BOX[1], 'blue', [
    '$m_t=\\beta_1m_{t-1}+(1-\\beta_1)\\,\\xi_t$',
    '$v_t=\\beta_2v_{t-1}+(1-\\beta_2)\\,\\Vert\\xi_t\\Vert_F^2/N$',
    '$u_t=\\hat m_t\\,/\\,(\\sqrt{\\hat v_t}+\u03f5)$'], size=6.5)

# panel 3: geodesic step at the origin
x, w = PX[3], PW[3]
panel(x, TY, w, TH, 'purple', 'Step at the origin', badge='3', second='Algorithm 1, line 8')
cx, cy, r = x + 34, TILE_Y + 13, 15.5
ball(cx, cy, r)
dot((cx, cy))
txt(cx - 4.4, cy - 4.6, '$0$', size=6.5, bbox=dict(boxstyle='round,pad=0.12', fc=BALL_FILL, ec='none'))
arrow((cx, cy), (cx + 10.0, cy + 7.6), col=C['purple']['edge'], lw=1.3, ms=6)
txt(cx + r + 4.0, cy + 9.0, '$Z_t$', size=6.8, color=C['purple']['title'])
formula_box(x + 4, BOX[0], w - 8, BOX[1], 'purple', [
    '$u_t=U\\Sigma V^{\\top}$',
    '$Z_t=\\mathrm{Exp}_0(-\\eta_tu_t)$',
    '$\\;\\;\\;\\;=-U\\tanh(\\eta_t\\Sigma)\\,V^{\\top}$'], size=6.6)

# panel 4: Moebius addition
x, w = PX[4], PW[4]
panel(x, TY, w, TH, 'purple', 'Möbius addition', badge='4', second='Algorithm 1, lines 9–10')
cx, cy, r = x + 37, TILE_Y + 13, 15.5
ball(cx, cy, r)
pa, pb = (cx - 9.0, cy - 2.5), (cx + 7.5, cy + 6.0)
dot(pa); dot(pb, C['purple']['edge'])
arrow(pa, (pb[0] - 1.3, pb[1] - 0.2), col=C['purple']['edge'], lw=1.3, ms=6, conn='arc3,rad=-0.4')
txt(pa[0] + 5.2, pa[1] - 5.4, '$\\hat W_t$', size=6.6, bbox=dict(boxstyle='round,pad=0.12', fc=BALL_FILL, ec='none'))
txt(cx + r + 3.0, cy + 4.0, '$\\hat W_{t+1}$', size=6.6, color=C['purple']['title'], ha='left')
ax.plot([pb[0] + 1.5, cx + r + 2.6], [pb[1], cy + 4.0], color=C['purple']['edge'], lw=0.4, zorder=7)
formula_box(x + 4, BOX[0], w - 8, BOX[1], 'purple', [
    '$\\hat W_{t+1}=\\hat W_t\\oplus Z_t$',
    '$=\\hat W_t+P_t^{1/2}Z_t(I+\\hat W_t^{\\top}Z_t)^{-1}Q_t^{1/2}$',
    '$W_{t+1}=\\rho\\,\\hat W_{t+1}$'], size=6.5)

# arrows between the top panels
for k in range(4):
    x0 = PX[k] + PW[k]; x1 = PX[k + 1]
    arrow((x0 + 0.6, TILE_Y + 12), (x1 - 0.6, TILE_Y + 12), col='#2c6fd6', lw=1.6, ms=8)

# ================================================================== bottom row: geometry, frame, guarantees
BY, BH = 26.0, 72.0
CONT = BY + 46.0              # top of the content area of the bottom panels

# B1: the ball of whitened cross-correlations
x, w = 6.0, 180.0
panel(x, BY, w, BH, 'green', 'Contractions are cross-correlations',
      second='$\\Vert W\\Vert_2<1$ iff $W=\\mathbb{E}[\\tilde x\\tilde y^{\\top}]$ for a nondegenerate whitened Gaussian pair')
# Two number lines with the same timescales tau = 10, 10^2, 10^3 and a step of the same length on each.
# Top: the singular value sigma; the ticks bunch at the wall and the step leaves the ball.
# Bottom: the memory coordinate mu = artanh(sigma); the ticks are evenly spaced and the step stays inside.
STEP = 11.5                                   # printed length of the step on both lines (pt)
TAUS = (10.0, 100.0, 1000.0)
TLAB = ('10', '$10^2$', '$10^3$')
LO, HI = x + 6.0, x + 79.0                    # extent of both lines
SIG_WALL = HI                                 # sigma = 1
EUC_Y, MEM_Y = BY + 36.5, BY + 13.0
TICK_C, EUC_C, MEM_C, WALL_C = '#5b6570', '#d9822b', '#2c9e5c', '#1d4fae'


def sig_x(s):
    return LO + (SIG_WALL - LO) * s


def mu_x(mu, mu_max=4.6):
    return LO + (HI - 4.0 - LO) * mu / mu_max


# top line: sigma in [0, 1)
ax.plot([LO, SIG_WALL], [EUC_Y, EUC_Y], color=INK, lw=0.8, zorder=4, solid_capstyle='butt')
ax.plot([SIG_WALL, SIG_WALL], [EUC_Y - 4.6, EUC_Y + 4.6], color=WALL_C, lw=1.9, zorder=5, solid_capstyle='butt')
ax.plot([LO, LO], [EUC_Y - 1.8, EUC_Y + 1.8], color=INK, lw=0.7, zorder=4)
txt(LO, EUC_Y - 5.6, '0', size=5.9, color=SUB)
txt(SIG_WALL, EUC_Y - 7.6, 'wall', size=5.9, color=WALL_C)
for tau in TAUS:
    xs = sig_x(1.0 - 1.0 / tau)
    ax.plot([xs, xs], [EUC_Y - 1.8, EUC_Y + 1.8], color=EUC_C, lw=0.7, zorder=4)
xb0, xb1 = sig_x(0.9), SIG_WALL - 0.8
ax.plot([xb0, xb0, xb1, xb1], [EUC_Y + 3.0, EUC_Y + 4.4, EUC_Y + 4.4, EUC_Y + 3.0], color=EUC_C, lw=0.55, zorder=4)
txt(xb0 - 1.4, EUC_Y + 3.3, '$\\tau=10,10^2,10^3$', size=5.9, color='#b65e09', ha='right')
xs0 = sig_x(0.9)
arrow((xs0, EUC_Y - 2.6), (xs0 + STEP, EUC_Y - 2.6), col='#8f99a4', lw=0.9, ms=4.2, ls=(0, (2, 1.2)))
txt(LO + 0.5, EUC_Y + 9.4, '$\\sigma$ (Euclidean)', size=6.2, color=INK, ha='left')
# bottom line: mu in [0, infinity)
ax.plot([LO, HI - 2.0], [MEM_Y, MEM_Y], color=INK, lw=0.8, zorder=4, solid_capstyle='butt')
arrow((HI - 3.0, MEM_Y), (HI + 1.2, MEM_Y), col=INK, lw=0.8, ms=3.8)
ax.plot([LO, LO], [MEM_Y - 1.8, MEM_Y + 1.8], color=INK, lw=0.7, zorder=4)
txt(LO, MEM_Y - 5.6, '0', size=5.9, color=SUB)
txt(HI + 0.6, MEM_Y - 5.6, '$\\infty$', size=6.2, color=WALL_C)
for tau, lab_ in zip(TAUS, TLAB):
    s_ = 1.0 - 1.0 / tau
    xm = mu_x(np.arctanh(s_))
    ax.plot([xm, xm], [MEM_Y - 1.8, MEM_Y + 1.8], color=MEM_C, lw=0.9, zorder=4)
    txt(xm, MEM_Y - 5.6, lab_, size=5.9, color='#1d7a43')
xm0 = mu_x(np.arctanh(0.99))
arrow((xm0, MEM_Y + 2.8), (xm0 + STEP, MEM_Y + 2.8), col=C['purple']['edge'], lw=1.0, ms=4.2)
txt(LO + 0.5, MEM_Y + 8.0, "$\\mu=\\mathrm{artanh}\\,\\sigma$ (Fisher's $z$)", size=6.2, color=INK, ha='left')
formula_box(x + 88, BY + 5.0, 87, 42.0, 'green', [
    '$\\sigma_i(W)$ = canonical correlations',
    "$\\mu_i=\\mathrm{artanh}\\,\\sigma_i$ (Fisher's $z$)",
    '$\\mu_i=\\frac{1}{2}\\log\\tilde\\tau_i,\\;\\; d(0,W)=\\Vert\\mu(W)\\Vert_2$',
    'the wall $\\Vert W\\Vert_2=1$ is infinitely far'], size=6.5)

# B2: the Moebius frame
x, w = 192.0, 150.0
panel(x, BY, w, BH, 'blue', 'Möbius frame, no transport', second='the first moment keeps its chart coordinates')
cx, cy, R_ = x + 25.0, BY + 33.5, 18.0
ax.add_patch(Circle((cx, cy), R_, facecolor='#ffffff', edgecolor=BALL_EDGE, lw=1.0, zorder=3))
pa, pb = (cx - 8.0, cy - 9.0), (cx + 4.0, cy + 3.0)
ax.plot([pa[0], pb[0]], [pa[1], pb[1]], color='#b8c2cc', lw=0.7, ls=(0, (1, 1.2)), zorder=4)   # the step A -> B
dot(pa); dot(pb)
V_, ROT = (7.1, 8.4), np.deg2rad(-45.0)          # the first moment, and the holonomy rotation of transport
VT = (V_[0] * np.cos(ROT) - V_[1] * np.sin(ROT), V_[0] * np.sin(ROT) + V_[1] * np.cos(ROT))
arrow(pa, (pa[0] + V_[0], pa[1] + V_[1]), col='#2c6fd6', lw=1.1, ms=5)
arrow(pb, (pb[0] + V_[0], pb[1] + V_[1]), col='#2c6fd6', lw=1.1, ms=5)
arrow(pb, (pb[0] + VT[0], pb[1] + VT[1]), col='#8f99a4', lw=0.9, ms=4.5, ls=(0, (2, 1.4)))
a0, a1 = np.degrees(np.arctan2(VT[1], VT[0])), np.degrees(np.arctan2(V_[1], V_[0]))
ax.add_patch(Arc(pb, 15.0, 15.0, theta1=a0 + 5, theta2=a1 - 7, color='#6b7682', lw=0.8, zorder=4))
txt(pa[0] + 3.0, pa[1] - 3.0, '$A$', size=6.5)
txt(pb[0] - 1.6, pb[1] + 3.4, '$B$', size=6.5, ha='right')
for yy, col_, ls_, lab_, tcol in ((BY + 11.6, '#2c6fd6', '-', 'M\u00f6bius frame', '#1d4fae'),
                                  (BY + 5.4, '#8f99a4', (0, (2, 1.4)), 'transport', SUB)):
    arrow((x + 6.0, yy), (x + 15.0, yy), col=col_, lw=1.0, ms=4.5, ls=ls_)
    txt(x + 17.5, yy, lab_, size=5.9, color=tcol, ha='left')
formula_box(x + 50, BY + 5.0, 95, 42.0, 'blue', [
    '$\\Theta_{A\\to B}(X)=P_B^{1/2}P_A^{-1/2}\\,X\\,Q_A^{-1/2}Q_B^{1/2}$',
    '$\\Theta_{B\\to C}\\circ\\Theta_{A\\to B}=\\Theta_{A\\to C}$',
    'isometric and path independent',
    'transport adds a holonomy rotation'], size=6.5)

# B3: guarantees of one step
x, w = 348.0, 132.0
panel(x, BY, w, BH, 'gray', 'What the analysis guarantees', second='proved in exact arithmetic (Section 4)')
rows = [
    ('exact length', '$d(\\hat W_t,\\hat W_{t+1})=\\eta_t\\Vert u_t\\Vert_F$'),
    ('stays stable', '$\\Vert W_t\\Vert_2<\\rho$ for all $t$'),
    ('memory control', '$|\\Delta\\log\\tilde\\tau_i|\\leq 2\\,\\eta_t\\Vert u_t\\Vert_F$'),
    ('rate', '$O(T^{-1/2})$ stationarity'),
    ('cost', 'two SVDs, $O(Np)$, $N=mn$'),
]
rbox(x + 4, BY + 5.0, w - 8, 42.0, C['gray']['edge'], '#ffffff', lw=0.6, r=2.5, z=2)
for k, (a, b) in enumerate(rows):
    yy = BY + 41.2 - k * 8.15
    ax.add_patch(Circle((x + 9.0, yy), 1.5, color='#2c9e5c', zorder=5))
    txt(x + 12.5, yy, a, size=5.9, color=SUB, ha='left')
    txt(x + 50.5, yy, b, size=fit_size([r_[1] for r_ in rows], w - 50.5 - 8, 6.4), ha='left')

# ================================================================== leaders: each bottom card explains a top step
for xc, col in ((PX[0] + PW[0] / 2, 'green'), (PX[2] + PW[2] / 2, 'blue'), (PX[4] + PW[4] / 2, 'gray')):
    arrow((xc, BY + BH + 0.2), (xc, TY - 0.2), col=C[col]['edge'], lw=1.1, ms=5.2)

# ================================================================== next-iteration loop around the figure
LOOP = C['purple']['edge']
lyb = 17.0                     # height of the bottom segment
xr, xl = W - 2.0, 2.0
ax.plot([PX[4] + PW[4], xr, xr, xl, xl], [TY + 70, TY + 70, lyb, lyb, TY + 70], color=LOOP, lw=1.1,
        zorder=1, solid_joinstyle='round')
arrow((xl, TY + 70), (PX[0] + 0.2, TY + 70), col=LOOP, lw=1.1, ms=5)
lab = txt(W / 2, lyb, 'next iteration:  $(\\hat W_t,\\,m_t,\\,v_t)\\leftarrow(\\hat W_{t+1},\\,m_t,\\,v_t)$', size=6.3,
          color=LOOP, z=9)
lw_ = width_pt(lab)
rbox(W / 2 - lw_ / 2 - 4, lyb - 4.3, lw_ + 8, 8.6, LOOP, '#ffffff', lw=0.6, r=2.0, z=8)

# ================================================================== legend
items = [('blue', 'weight and first moment'), ('orange', 'gradient'),
         ('green', 'square-root factors $P^{1/2},Q^{1/2}$'), ('purple', 'geodesic step'), ('gray', 'guarantees')]
texts, widths = [], []
for col, labtxt in items:
    t = txt(0, 0, labtxt, size=6.4, ha='left')
    texts.append(t); widths.append(width_pt(t))
arrow_w = 15 + 3 + width_pt(txt(-100, -100, 'computation', size=6.4, ha='left'))
total = sum(8 + 3 + wd for wd in widths) + arrow_w + 14 * len(items)
lx = (W - total) / 2
ly = 6.0
for (col, labtxt), t, wd in zip(items, texts, widths):
    tile(lx, ly - 3.6, 7.2, 7.2, 2, 2, col)
    t.set_position((lx + 10.0, ly)); lx += 10.0 + wd + 14
ax.add_patch(FancyArrowPatch((lx, ly), (lx + 15, ly), arrowstyle='-|>', mutation_scale=6, color='#2c6fd6', lw=1.2,
                             shrinkA=0, shrinkB=0))
txt(lx + 18, ly, 'computation', size=6.4, ha='left')

fig.savefig(output_path('fig_method.pdf'))
fig.savefig(output_path('fig_method.png'), dpi=300)
print('saved')

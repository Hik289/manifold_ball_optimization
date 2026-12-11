"""Figure 1: one CorrelationAdam iteration on a contractive weight (vector PDF, text typeset by LaTeX).

Top row: the update of Algorithm 1 on the current iterate (square-root factors, chart gradient, moments in
the Moebius frame, geodesic step at the origin, Moebius addition). Bottom row: why the matrix-ball geometry
is used (contractions are whitened cross-correlations, memory coordinates), the Moebius frame that carries
the first moment, and the guarantees of one step. The disks are drawn exactly: the 2 x 2 matrices
a I + b J (J the rotation by 90 degrees) form a totally geodesic Poincare disk in the ball, on which Moebius
addition is (a + z) / (1 + conj(a) z) and the Moebius frame is a positive scaling. Rings are at equally spaced
geodesic distances, geodesics are arcs orthogonal to the boundary, and the purple ring is the sphere of
radius eta_t ||u_t||_F about the origin (step 3) and about W_t (step 4).
Coordinates are in points of the printed figure (6.75 in wide). Text is typeset by LaTeX (TeX and dvipng needed).
Run:  python figures/fig_method.py  (writes figures/out/fig_method.pdf and .png)
"""
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, FancyArrowPatch
from matplotlib.colors import to_rgb
import matplotlib.patheffects as pe
from paths import output_path

mpl.rcParams.update({
    'text.usetex': True,
    'text.latex.preamble': (r'\usepackage[T1]{fontenc}\usepackage{amsmath}\usepackage{newtxtext}'
                            r'\usepackage{newtxmath}\usepackage[scaled=0.92]{helvet}'
                            r'\renewcommand{\familydefault}{\sfdefault}'
                            r'\DeclareMathOperator{\Exp}{Exp}\DeclareMathOperator{\artanh}{artanh}'
                            r'\DeclareMathOperator{\grad}{grad}'
                            r'\thickmuskip=4mu plus 2mu\medmuskip=3mu plus 1mu\thinmuskip=2.5mu'),
    'font.family': 'sans-serif', 'pdf.fonttype': 42,
})
W, H = 486.0, 212.0          # points (6.75 in x 2.94 in), the size of the previous figure

C = {   # edge, title, panel fill, cell colors light -> dark
    'blue':   dict(edge='#3d72c8', title='#1f4a93', fill='#f4f8fe', l='#d3e3f8', d='#3f7fd6'),
    'orange': dict(edge='#e0893a', title='#a4560f', fill='#fff8ef', l='#fde3c5', d='#ec9140'),
    'green':  dict(edge='#3a9c6b', title='#1d6b44', fill='#f2faf6', l='#cdebd9', d='#3aa56f'),
    'purple': dict(edge='#8a62c8', title='#583592', fill='#f8f4fd', l='#e5daf7', d='#9470d4'),
    'gray':   dict(edge='#a0a9b3', title='#3c4651', fill='#f6f7f9', l='#e3e7eb', d='#8a949e'),
}
INK, SUB = '#1c2128', '#5f6873'
BALL_EDGE = '#2a5bb0'
FLOW = '#3d72c8'             # computation arrows
TRANSPORT = '#8f99a4'

fig = plt.figure(figsize=(W / 72, H / 72))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect('equal'); ax.axis('off')
R = fig.canvas.get_renderer()


def mix(c0, c1, t):
    a, b = np.array(to_rgb(c0)), np.array(to_rgb(c1))
    return tuple(a + (b - a) * t)


def rbox(x, y, w, h, edge, fill, lw=0.7, r=3.5, ls='-', z=1):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', facecolor=fill,
                       edgecolor=edge, lw=lw, ls=ls, zorder=z)
    ax.add_patch(p)
    return p


def txt(x, y, s, size=6.2, color=INK, ha='center', va='center', z=6, **kw):
    return ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, zorder=z, **kw)


def width_pt(t):
    return t.get_window_extent(renderer=R).width * 72 / fig.dpi


def fit_size(strings, maxw, start):
    """Largest font size <= start at which every string is at most maxw points wide (measured at the size
    itself, since LaTeX scales sub- and superscripts nonlinearly at small sizes)."""
    size = start
    for _ in range(8):
        widest = 0.0
        for s_ in strings:
            t = txt(-900, -900, s_, size=size)
            widest = max(widest, width_pt(t)); t.remove()
        if widest <= maxw:
            return size
        size *= 0.995 * maxw / widest
    return size


def arrow(p, q, col=FLOW, lw=1.0, ms=6.0, z=7, conn='arc3,rad=0', ls='-', style='-|>'):
    a = FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, color=col, lw=lw, zorder=z,
                        connectionstyle=conn, shrinkA=0, shrinkB=0, linestyle=ls, joinstyle='miter',
                        capstyle='butt')
    ax.add_patch(a)
    return a


def badge(x, y, s, col):
    ax.add_patch(Circle((x, y), 4.3, facecolor=C[col]['edge'], edgecolor='none', zorder=5))
    txt(x, y - 0.1, r'\textbf{%s}' % s, size=5.9, color='white')


def panel(x, y, w, h, col, title, num=None, second=None):
    """Rounded panel with a bold colored title, an optional step number and a gray second line."""
    c = C[col]
    rbox(x, y, w, h, c['edge'], c['fill'], lw=0.75, r=4.0)
    tx = x + 5.0
    if num is not None:
        badge(x + 9.3, y + h - 8.4, num, col)
        tx = x + 16.4
    txt(tx, y + h - 8.4, r'\textbf{%s}' % title, size=7.3, color=c['title'], ha='left')
    if second:
        txt(x + 5.0, y + h - 17.2, second, size=fit_size([second], w - 10, 5.7), color=SUB, ha='left')


def tile(x, y, w, h, rows, cols, col, label=None, dims=None, kind='rand', seed=0, lsize=6.3, ldy=4.3):
    """Matrix tile: shaded cells (a random matrix, a positive definite one, or a scalar) in a rounded frame."""
    rng = np.random.default_rng(seed)
    if kind == 'spd':                                     # I - (small symmetric part): strong diagonal
        v = rng.uniform(0.0, 0.32, (rows, cols)); v = (v + v.T) / 2; np.fill_diagonal(v, 0.92)
    elif kind == 'scalar':
        v = np.full((rows, cols), 0.75)
    else:
        v = rng.uniform(0.08, 0.92, (rows, cols))
    clip = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1.1', transform=ax.transData)
    dx, dy = w / cols, h / rows
    for i in range(rows):
        for j in range(cols):
            r = Rectangle((x + j * dx, y + h - (i + 1) * dy), dx, dy, facecolor=mix(C[col]['l'], C[col]['d'], v[i, j]),
                          edgecolor='white', lw=0.32, zorder=3)
            ax.add_patch(r); r.set_clip_path(clip)
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1.1', fill=False,
                                edgecolor=C[col]['edge'], lw=0.55, zorder=4))
    if label:
        txt(x + w / 2, y + h + ldy, label, size=lsize)
    if dims:
        txt(x + w / 2, y - 3.9, dims, size=5.4, color=SUB)


def card(x, y, w, h, col, rows, size=6.1, gap=None):
    """White formula card with a thin border in the panel color."""
    size = fit_size(rows, w - 9, size)
    rbox(x, y, w, h, mix(C[col]['edge'], '#ffffff', 0.35), '#ffffff', lw=0.5, r=2.6, z=2)
    n = len(rows)
    gap = gap or h / (n + 0.35)
    top = y + h / 2 + gap * (n - 1) / 2
    for k, s in enumerate(rows):
        txt(x + w / 2, top - k * gap, s, size=size)


# ------------------------------------------------------------------ the disk (scalar picture of the ball)
def mob(a, z):                       # Moebius addition of the disk, a (+) z
    return (a + z) / (1 + np.conj(a) * z)


def disk(cx, cy, r, center=0j, rings=(0.36, 0.72, 1.08, 1.44, 1.80), z=3, hi=None):
    """Disk shaded toward the boundary, with rings at equal geodesic distance from `center`; the ring at
    distance `hi` is drawn solid in the step color."""
    for k in range(48, 0, -1):                            # radial shading, darker near the wall
        t = (k / 48) ** 3
        ax.add_patch(Circle((cx, cy), r * k / 48, facecolor=mix('#ffffff', '#d6e4f7', t), edgecolor='none',
                            zorder=z))
    a = center
    for d in rings:                                       # circle of radius s = tanh(d) about the origin, moved by a (+) .
        s = np.tanh(d)
        cen = a * (1 - s ** 2) / (1 - abs(a) ** 2 * s ** 2)
        rad = s * (1 - abs(a) ** 2) / (1 - abs(a) ** 2 * s ** 2)
        if hi is not None and abs(d - hi) < 1e-9:
            ax.add_patch(Circle((cx + r * cen.real, cy + r * cen.imag), r * rad, fill=False,
                                edgecolor=mix(C['purple']['edge'], '#ffffff', 0.25), lw=0.6, zorder=z + 0.6))
        else:
            ax.add_patch(Circle((cx + r * cen.real, cy + r * cen.imag), r * rad, fill=False, edgecolor='#93b3e2',
                                lw=0.45, ls=(0, (2.2, 1.6)), zorder=z + 0.5))
    ax.add_patch(Circle((cx, cy), r, fill=False, edgecolor=BALL_EDGE, lw=1.0, zorder=z + 1))


def to_xy(cx, cy, r, w):
    return cx + r * w.real, cy + r * w.imag


def geodesic(cx, cy, r, a, b, n=60):
    """Points of the geodesic from a to b in the disk (image of a straight segment at the origin)."""
    zt = (b - a) / (1 - np.conj(a) * b)
    pts = np.array([mob(a, s * zt) for s in np.linspace(0, 1, n)])
    return cx + r * pts.real, cy + r * pts.imag


def dot(p, col=INK, r=1.3, z=9):
    ax.add_patch(Circle(p, r, facecolor=col, edgecolor='white', lw=0.35, zorder=z))


def curve_arrow(xs, ys, col, lw=1.1, ms=5.5, z=8):
    ax.plot(xs[:-3], ys[:-3], color=col, lw=lw, zorder=z, solid_capstyle='round')
    arrow((xs[-4], ys[-4]), (xs[-1], ys[-1]), col=col, lw=lw, ms=ms, z=z)


# ================================================================== top row: the update
TY, TH = 104.0, 104.0
PW = [78.0, 92.0, 100.0, 70.0, 106.0]         # panel widths; gaps of 7 pt, right edge at 480
PX = [6.0 + sum(PW[:k]) + 7.0 * k for k in range(5)]
TILE_Y = TY + 48.0            # bottom of the tiles
MID = TILE_Y + 12.0           # vertical center of the tiles
CARD = (TY + 4.5, 34.0)       # formula cards: bottom and height

# panel 0: the contractive weight and its square-root factors
x, w = PX[0], PW[0]
panel(x, TY, w, TH, 'blue', 'Contractive weight', second=r'current iterate, $\lVert\hat W_t\rVert_2<1$')
tile(x + 5, TILE_Y, 19, 24, 6, 5, 'blue', r'$\hat W_t$', r'$m\times n$', seed=1)
txt(x + 32.0, MID + 5.2, 'SVD', size=5.4, color=SUB)
arrow((x + 26.5, MID), (x + 37.5, MID), col=C['green']['edge'], lw=0.8, ms=4.6)
tile(x + 41, MID - 8, 16, 16, 4, 4, 'green', r'$P_t^{1/2}$', r'$m\times m$', kind='spd', seed=2, lsize=6.1)
tile(x + 61, MID - 6.5, 13, 13, 3, 3, 'green', r'$Q_t^{1/2}$', r'$n\times n$', kind='spd', seed=3, lsize=6.1)
card(x + 4, CARD[0], w - 8, CARD[1], 'blue', [
    r'$\hat W_t=W_t/\rho$',
    r'$P_t=I_m-\hat W_t\hat W_t^{\top}$',
    r'$Q_t=I_n-\hat W_t^{\top}\hat W_t$'])

# panel 1: chart gradient
x, w = PX[1], PW[1]
panel(x, TY, w, TH, 'orange', 'Chart gradient', num='1', second=r'gradient in the M\"obius chart at $\hat W_t$')
tile(x + 4.5, MID - 7, 14, 14, 4, 4, 'green', r'$P_t^{1/2}$', None, kind='spd', seed=2, lsize=6.1)
txt(x + 21.8, MID, r'$\times$', size=7.2, color=SUB)
tile(x + 25.2, TILE_Y, 20, 24, 6, 5, 'orange', r'$G_t$', r'$m\times n$', seed=4)
txt(x + 48.6, MID, r'$\times$', size=7.2, color=SUB)
tile(x + 52.0, MID - 5.5, 11, 11, 3, 3, 'green', r'$Q_t^{1/2}$', None, kind='spd', seed=3, lsize=6.1)
txt(x + 67.6, MID, r'$=$', size=7.2, color=SUB)
tile(x + 72.5, TILE_Y, 14, 24, 6, 4, 'orange', r'$\xi_t$', r'$m\times n$', seed=5)
card(x + 4, CARD[0], w - 8, CARD[1], 'orange', [
    r'$\xi_t=\rho\,P_t^{1/2}G_tQ_t^{1/2}$',
    r'$\lVert\xi_t\rVert_F=\lVert\grad f(\hat W_t)\rVert_{\hat W_t}$',
    r'shrinks $G_t$ near the wall'])

# panel 2: moments in the Moebius frame
x, w = PX[2], PW[2]
panel(x, TY, w, TH, 'blue', r'M\"obius-frame moments', num='2', second='Adam moments in chart coordinates')
tile(x + 8, TILE_Y, 14, 24, 6, 4, 'blue', r'$m_{t-1}$', None, seed=6, lsize=6.1)
txt(x + 27.2, MID, r'$+$', size=7.2, color=SUB)
tile(x + 32.5, TILE_Y, 14, 24, 6, 4, 'orange', r'$\xi_t$', None, seed=5, lsize=6.1)
txt(x + 52.0, MID, r'$\to$', size=7.2, color=SUB)
tile(x + 57.5, TILE_Y, 14, 24, 6, 4, 'blue', r'$m_t$', None, seed=7, lsize=6.1)
tile(x + 82.0, MID - 4.5, 9, 9, 1, 1, 'blue', r'$v_t$', 'scalar', kind='scalar', lsize=6.1)
card(x + 4, CARD[0], w - 8, CARD[1], 'blue', [
    r'$m_t=\beta_1m_{t-1}+(1-\beta_1)\,\xi_t$',
    r'$v_t=\beta_2v_{t-1}+(1-\beta_2)\lVert\xi_t\rVert_F^2/N$',
    r'$u_t=\hat m_t/(\sqrt{\hat v_t}+\epsilon)$'])

# the step drawn in panels 3 and 4: Z_t at the origin, then moved to W_t by Moebius addition
D_STEP = 1.08                                         # geodesic length of the step, eta_t ||u_t||_F
A_PT = 0.60 * np.exp(1j * np.deg2rad(230))           # \hat W_t
Z_PT = np.tanh(D_STEP) * np.exp(1j * np.deg2rad(10))  # Z_t, on the ring of radius D_STEP about 0
B_PT = mob(A_PT, Z_PT)                                # \hat W_{t+1}, on the ring of radius D_STEP about \hat W_t
RD = 18.5                                             # disk radius in the top row

# panel 3: geodesic step at the origin
x, w = PX[3], PW[3]
panel(x, TY, w, TH, 'purple', 'Geodesic step', num='3', second=r'from $0$, of length $\eta_t\lVert u_t\rVert_F$')
cx, cy = x + w / 2 - 4.0, MID + 1.0
disk(cx, cy, RD, hi=D_STEP)
dot((cx, cy))
txt(cx - 3.4, cy + 0.2, r'$0$', size=5.8)
xs, ys = geodesic(cx, cy, RD, 0j, Z_PT)
curve_arrow(xs, ys, C['purple']['edge'], lw=1.15, ms=5.2)
pz = to_xy(cx, cy, RD, Z_PT)
dot(pz, col=C['purple']['edge'], r=1.25)
txt(cx + RD + 3.2, pz[1] + 5.0, r'$Z_t$', size=6.1, color=C['purple']['title'], ha='left')
ax.plot([pz[0] + 1.1, cx + RD + 2.8], [pz[1] + 0.8, pz[1] + 4.6], color=C['purple']['edge'], lw=0.35, zorder=7)
card(x + 4, CARD[0], w - 8, CARD[1], 'purple', [
    r'$u_t=U\Sigma V^{\top}$',
    r'$Z_t=\Exp_0(-\eta_tu_t)$',
    r'$\phantom{Z_t}=-U\tanh(\eta_t\Sigma)V^{\top}$'])

# panel 4: Moebius addition
x, w = PX[4], PW[4]
panel(x, TY, w, TH, 'purple', r'M\"obius addition', num='4', second=r'the step moved to $\hat W_t$')
cx, cy = x + w / 2 - 2.0, MID + 1.0
disk(cx, cy, RD, center=A_PT, hi=D_STEP)
xs, ys = geodesic(cx, cy, RD, A_PT, B_PT)
curve_arrow(xs, ys, C['purple']['edge'], lw=1.15, ms=5.2)
pa, pb = to_xy(cx, cy, RD, A_PT), to_xy(cx, cy, RD, B_PT)
dot(pa); dot(pb, col=C['purple']['edge'], r=1.25)
txt(pa[0] - 1.6, pa[1] + 4.6, r'$\hat W_t$', size=6.1, ha='right', z=10,
    path_effects=[pe.withStroke(linewidth=2.2, foreground='white')])
txt(cx + RD + 3.2, pb[1] - 3.0, r'$\hat W_{t+1}$', size=6.1, color=C['purple']['title'], ha='left')
ax.plot([pb[0] + 1.2, cx + RD + 2.8], [pb[1] - 0.5, pb[1] - 3.0], color=C['purple']['edge'], lw=0.35, zorder=7)
card(x + 4, CARD[0], w - 8, CARD[1], 'purple', [
    r'$\hat W_{t+1}=\hat W_t\oplus Z_t$',
    r'$=\hat W_t+P_t^{1/2}Z_t(I_n+\hat W_t^{\top}Z_t)^{-1}Q_t^{1/2}$',
    r'$W_{t+1}=\rho\,\hat W_{t+1}$'])

# arrows between the top panels
for k in range(4):
    x0 = PX[k] + PW[k]; x1 = PX[k + 1]
    arrow((x0 + 0.5, MID), (x1 - 0.4, MID), col=FLOW, lw=1.5, ms=7.5)

# ================================================================== bottom row
BY, BH = 25.0, 72.0

# B1: contractions are whitened cross-correlations; memory coordinates
x, w = 6.0, 180.0
panel(x, BY, w, BH, 'green', 'Contractions are cross-correlations',
      second=r'$\lVert W\rVert_2<1$ iff $W=\mathbb{E}[\tilde x\tilde y^{\top}]$ for a nondegenerate whitened Gaussian pair')
TAUS = (10.0, 100.0, 1000.0)
SIGS = [(t - 1) / (t + 1) for t in TAUS]             # tilde tau = (1 + s) / (1 - s)
MUS = [np.arctanh(s) for s in SIGS]                   # = 0.5 log tilde tau: evenly spaced
L0, L1 = x + 12.0, x + 104.0                          # extent of both rulers
SIG_Y, MU_Y = BY + 42.5, BY + 11.0                    # the two rulers
SC, SC_Y = 15.0, BY + 20.5                            # size and bottom of the scatter squares
EUC_C, MEM_C, WALL_C = '#cf7a2c', '#2f8f5f', BALL_EDGE


def mu_x(m):
    return L0 + 4.0 + (L1 - 10.0 - L0 - 4.0) * (m - 0.25) / 3.5


def sig_x(s):
    return L0 + (L1 - L0) * s


# sigma ruler: the three timescales crowd against the wall sigma = 1
ax.plot([L0, L1], [SIG_Y, SIG_Y], color=INK, lw=0.6, zorder=4, solid_capstyle='butt')
ax.plot([L0, L0], [SIG_Y - 1.4, SIG_Y + 1.4], color=INK, lw=0.55, zorder=4)
ax.plot([L1, L1], [SIG_Y - 3.6, SIG_Y + 3.6], color=WALL_C, lw=1.5, zorder=5, solid_capstyle='butt')
txt(x + 6.2, SIG_Y, r'$\sigma$', size=6.3, color=INK)
txt(L0, SIG_Y + 4.0, r'$0$', size=5.4, color=SUB)
txt(L1, SIG_Y + 6.0, r'$1$', size=5.4, color=WALL_C)
# mu ruler: evenly spaced, the wall at infinite distance
ax.plot([L0, L1 - 1.2], [MU_Y, MU_Y], color=INK, lw=0.6, zorder=4, solid_capstyle='butt')
arrow((L1 - 2.2, MU_Y), (L1 + 1.6, MU_Y), col=INK, lw=0.6, ms=3.4)
ax.plot([L0, L0], [MU_Y - 1.4, MU_Y + 1.4], color=INK, lw=0.55, zorder=4)
txt(x + 6.2, MU_Y, r'$\mu$', size=6.3, color=INK)
txt(L0, MU_Y - 4.3, r'$0$', size=5.4, color=SUB)
txt(L1 + 1.2, MU_Y - 4.3, r'$\infty$', size=5.8, color=WALL_C)
rng = np.random.default_rng(11)
g = rng.standard_normal((2, 260))
for s, m, lab in zip(SIGS, MUS, (r'$\tilde\tau=10$', r'$10^2$', r'$10^3$')):
    xs_, xm = sig_x(s), mu_x(m)
    ax.plot([xs_, xs_], [SIG_Y - 1.5, SIG_Y + 1.5], color=EUC_C, lw=0.75, zorder=5)
    ax.plot([xm, xm], [MU_Y - 1.5, MU_Y + 1.5], color=MEM_C, lw=0.85, zorder=5)
    txt(xm, MU_Y - 4.3, lab, size=5.4, color=MEM_C)
    # a whitened Gaussian pair with correlation s:  y = s x + sqrt(1 - s^2) e
    xx = g[0]; yy = s * g[0] + np.sqrt(1 - s ** 2) * g[1]
    rbox(xm - SC / 2, SC_Y, SC, SC, '#c3cdd8', '#ffffff', lw=0.4, r=1.3, z=3)
    k = 0.14 * SC
    keep = (abs(xx) < 3.3) & (abs(yy) < 3.3)
    ax.scatter(xm + k * xx[keep], SC_Y + SC / 2 + k * yy[keep], s=0.32, color=MEM_C, alpha=0.8, lw=0, zorder=4)
    ax.plot([xm, xs_], [SC_Y + SC + 0.7, SIG_Y - 2.0], color=EUC_C, lw=0.4, ls=(0, (1.3, 1.1)), zorder=3)
    ax.plot([xm, xm], [SC_Y - 0.7, MU_Y + 2.0], color=MEM_C, lw=0.4, ls=(0, (1.3, 1.1)), zorder=3)
card(x + 111, BY + 5.5, 64, 43.0, 'green', [
    r'$\sigma_i$: canonical correlations',
    r"$\mu_i=\artanh\sigma_i$ (Fisher's $z$)",
    r'$\mu_i=\tfrac12\log\tilde\tau_i$',
    r'$d(0,W)=\lVert\mu(W)\rVert_2$',
    r'wall $\sigma_i=1$ at $\mu_i=\infty$'], size=5.7)

# B2: the Moebius frame (path independent) against parallel transport (holonomy)
x, w = 192.0, 150.0
panel(x, BY, w, BH, 'blue', r'M\"obius frame, no transport', second='the first moment keeps its chart coordinates')
cx, cy, RB = x + 27.5, BY + 28.0, 21.0
disk(cx, cy, RB, rings=(0.5, 1.0, 1.5))
PA = 0.62 * np.exp(1j * np.deg2rad(218)); PB = 0.66 * np.exp(1j * np.deg2rad(328)); PC = 0.50 * np.exp(1j * np.deg2rad(92))
for p_, q_ in ((PA, PB), (PB, PC), (PA, PC)):
    xs, ys = geodesic(cx, cy, RB, p_, q_)
    ax.plot(xs, ys, color='#8f9aa6', lw=0.5, zorder=6, ls=(0, (1.6, 1.2)) if (p_, q_) == (PA, PC) else '-')


def tangent_angle(p, q, at_end):
    xs, ys = geodesic(0, 0, 1, p, q, n=400)
    i, j = (-2, -1) if at_end else (0, 1)
    return np.arctan2(ys[j] - ys[i], xs[j] - xs[i])


def transport(theta, path):
    """Euclidean angle of a vector after parallel transport along a chain of geodesics (conformal metric:
    the angle to the tangent of each geodesic is constant)."""
    for p, q in zip(path[:-1], path[1:]):
        theta = theta + tangent_angle(p, q, True) - tangent_angle(p, q, False)
    return theta


TH0 = np.deg2rad(40.0)
LV = 8.5
pa_, pc_ = to_xy(cx, cy, RB, PA), to_xy(cx, cy, RB, PC)
arrow(pa_, (pa_[0] + LV * np.cos(TH0), pa_[1] + LV * np.sin(TH0)), col=FLOW, lw=1.0, ms=4.6, z=9)
LC = LV * (1 - abs(PC) ** 2) / (1 - abs(PA) ** 2)    # the frame rescales by the conformal factor
for path in ([PA, PC], [PA, PB, PC]):
    th_ = transport(TH0, path)
    arrow(pc_, (pc_[0] + LC * np.cos(th_), pc_[1] + LC * np.sin(th_)), col=TRANSPORT, lw=0.8, ms=4.2, z=8)
arrow(pc_, (pc_[0] + LC * np.cos(TH0), pc_[1] + LC * np.sin(TH0)), col=FLOW, lw=1.0, ms=4.6, z=9)
for p_, lab, dx_, dy_ in ((PA, r'$A$', -3.2, -2.8), (PB, r'$B$', 3.0, -2.6), (PC, r'$C$', -3.8, 0.6)):
    q = to_xy(cx, cy, RB, p_)
    dot(q, r=1.15)
    txt(q[0] + dx_, q[1] + dy_, lab, size=5.8)
# card with the formulas and a key for the two kinds of arrows
cxx, cw_ = x + 54.5, 91.0
rbox(cxx, BY + 5.5, cw_, 43.0, mix(C['blue']['edge'], '#ffffff', 0.35), '#ffffff', lw=0.5, r=2.6, z=2)
f1 = r'$\Theta_{A\to B}(X)=P_B^{1/2}P_A^{-1/2}XQ_A^{-1/2}Q_B^{1/2}$'
f2 = r'$\Theta_{B\to C}\circ\Theta_{A\to B}=\Theta_{A\to C}$'
fs2 = fit_size([f1], cw_ - 9, 5.9)
txt(cxx + cw_ / 2, BY + 40.5, f1, size=fs2)
txt(cxx + cw_ / 2, BY + 31.0, f2, size=fs2)
for yy, col_, lw_k, lab_ in ((BY + 20.5, FLOW, 1.0, r'frame: path independent'),
                             (BY + 11.5, TRANSPORT, 0.8, r'transport: path dependent')):
    arrow((cxx + 6.0, yy), (cxx + 15.0, yy), col=col_, lw=lw_k, ms=4.4)
    txt(cxx + 18.0, yy, lab_, size=5.6, ha='left')

# B3: guarantees of one step
x, w = 348.0, 132.0
panel(x, BY, w, BH, 'gray', 'What the analysis guarantees', second='proved in exact arithmetic (Section 4)')
rows = [
    ('exact step', r'$d(\hat W_t,\hat W_{t+1})=\eta_t\lVert u_t\rVert_F$'),
    ('stability', r'$\lVert W_t\rVert_2<\rho$ for every step size'),
    ('memory', r'$|\Delta\log\tilde\tau_i|\le2\eta_t\lVert u_t\rVert_F$ per step'),
    ('separation', r'$O(\log\tau_\star)$ steps, $\Omega(\tau_\star)$ if projected'),
    ('convergence', r'$O(T^{-1/2})$ stationarity'),
]
rbox(x + 4, BY + 5.5, w - 8, 42.0, mix(C['gray']['edge'], '#ffffff', 0.35), '#ffffff', lw=0.5, r=2.6, z=2)
FX = 47.0                                             # left edge of the statements
fs = fit_size([r_[1] for r_ in rows], w - FX - 7.0, 5.8)
for k, (a, b) in enumerate(rows):
    yy = BY + 42.0 - k * 7.9
    ax.add_patch(Circle((x + 9.4, yy), 2.0, facecolor='#3a9c6b', edgecolor='none', zorder=5))
    ax.plot([x + 8.4, x + 9.2, x + 10.6], [yy + 0.05, yy - 0.85, yy + 0.95], color='white', lw=0.55, zorder=6,
            solid_capstyle='round', solid_joinstyle='round')
    txt(x + 13.6, yy, a, size=5.6, color=SUB, ha='left')
    txt(x + FX, yy, b, size=fs, ha='left')

# ================================================================== leaders: each bottom panel explains a top step
for xc, col in ((PX[0] + PW[0] / 2, 'green'), (PX[2] + PW[2] / 2, 'blue'), (PX[4] + PW[4] / 2, 'gray')):
    arrow((xc, BY + BH + 0.3), (xc, TY - 0.3), col=C[col]['edge'], lw=0.9, ms=4.6)

# ================================================================== next-iteration loop around the figure
LOOP = C['purple']['edge']
lyb, xr, xl, ly_top = 15.5, W - 2.2, 2.2, MID
ax.plot([PX[4] + PW[4], xr, xr, xl, xl], [ly_top, ly_top, lyb, lyb, ly_top], color=LOOP, lw=0.9, zorder=1,
        solid_joinstyle='round')
arrow((xl, ly_top), (PX[0] + 0.3, ly_top), col=LOOP, lw=0.9, ms=4.8)
lab = txt(W / 2, lyb, r'next iteration $t\leftarrow t+1$: \ $m_t$ and $v_t$ carry over unchanged, without transport', size=5.9,
          color=C['purple']['title'], z=9)
lw_ = width_pt(lab)
rbox(W / 2 - lw_ / 2 - 4, lyb - 4.2, lw_ + 8, 8.4, LOOP, '#ffffff', lw=0.55, r=2.0, z=8)

# ================================================================== legend
items = [('blue', 'weight and first moment'), ('orange', 'gradient'),
         ('green', r'square-root factors $P_t^{1/2},Q_t^{1/2}$'), ('purple', 'geodesic step'), ('gray', 'guarantees')]
texts, widths = [], []
for col, labtxt in items:
    t = txt(0, 0, labtxt, size=5.8, ha='left')
    texts.append(t); widths.append(width_pt(t))
t_c = txt(0, 0, 'computation', size=5.8, ha='left'); w_c = width_pt(t_c)
GAP = 10.5
total = sum(9.2 + wd for wd in widths) + 14.8 + w_c + GAP * len(items)
lx, ly = (W - total) / 2, 5.6
for (col, labtxt), t, wd in zip(items, texts, widths):
    tile(lx, ly - 3.2, 6.4, 6.4, 2, 2, col, seed=9)
    t.set_position((lx + 9.2, ly)); lx += 9.2 + wd + GAP
for t, wd, col_, ls_ in ((t_c, w_c, FLOW, '-'),):
    arrow((lx, ly), (lx + 12, ly), col=col_, lw=1.0 if ls_ == '-' else 0.8, ms=4.8, ls=ls_)
    t.set_position((lx + 14.8, ly)); lx += 14.8 + wd + GAP

fig.savefig(output_path('fig_method.pdf'))
fig.savefig(output_path('fig_method.png'), dpi=300)
print('saved')

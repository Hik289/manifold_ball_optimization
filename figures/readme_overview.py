"""README figure: one CorrelationAdam iteration (assets/correlationadam_overview.png, 3400 x 1400 px).

A README edition of Figure 1 of the paper (figures/fig_method.py) with the same content, larger text and more
room. Top row: the update of Algorithm 1, from the current contractive weight to the chart gradient (1), the
Moebius-frame moments (2), the geodesic step at the origin (3) and Moebius addition back to the current point (4).
Bottom row: why the update uses the geometry of the matrix ball, the Moebius frame that carries the first moment,
and the guarantees proved in the paper. Coordinates are in points of an 11.33 in x 4.67 in canvas, saved at 300 dpi.
The text layout is tuned for Arial Narrow; without it matplotlib falls back to Arial or DejaVu Sans,
which are wider, and the script prints any labels that then overlap.

    python figures/readme_overview.py            # writes assets/correlationadam_overview.png
"""
import itertools
import os

import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, FancyArrowPatch, Arc

mpl.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial Narrow', 'Arial', 'DejaVu Sans'],
    'mathtext.fontset': 'stix',
})
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'assets', 'correlationadam_overview.png')
W, H = 816.0, 336.0                   # points: 11.33 in x 4.67 in, 3400 x 1400 px at 300 dpi
DPI = 300

C = {   # border, title, panel fill, light border of inner boxes, tile dark / light
    'blue':   dict(edge='#2c6fd6', title='#1d4fae', fill='#f0f5fd', soft='#a9c6f0', d='#3f86e4', l='#bcd6f7'),
    'orange': dict(edge='#e2801e', title='#b65e09', fill='#fff5ea', soft='#f3c28e', d='#ee8a2a', l='#fbd8b0'),
    'green':  dict(edge='#2c9e5c', title='#1d7a43', fill='#eef8f2', soft='#9fd3b4', d='#33a866', l='#bfe6cf'),
    'purple': dict(edge='#8a4fd0', title='#6a2fb0', fill='#f6f0fd', soft='#c9aceb', d='#9b62dd', l='#e0cff6'),
    'gray':   dict(edge='#8f99a4', title='#3f4954', fill='#f4f5f7', soft='#c5cbd2', d='#8c96a0', l='#dde1e6'),
}
INK, SUB = '#1b1f24', '#5b6570'
BALL_EDGE, BALL_FILL, RING = '#1d4fae', '#eef4fd', '#8fb3e8'
LOOP, FLOW, GRAYARROW = C['purple']['edge'], C['blue']['edge'], '#8f99a4'
RING_C = ['#86c9a2', '#3a9d66', '#1d6b3f']           # timescale rings tau = 10, 10^2, 10^3

# type sizes (pt); the smallest, 9.5 pt, is 11.6 px when GitHub shows the 3400 px image 1000 px wide
TS, SS, LS, DS, FS, BS = 13.5, 10.5, 12.0, 9.5, 11.0, 10.5   # title, subtitle, symbol, small, formula, body
LW_PANEL, LW_BOX, LW_TILE, LW_FLOW, LW_LOOP, LW_THIN = 1.2, 0.8, 0.8, 2.4, 1.5, 1.2

fig = plt.figure(figsize=(W / 72, H / 72), dpi=DPI)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect('equal'); ax.axis('off')
REND = fig.canvas.get_renderer()
TEXTS = []                            # (artist, owner) for the overlap check at the end


def rbox(x, y, w, h, edge, fill, lw=LW_BOX, r=4.0, z=1, ls='-'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', facecolor=fill,
                                edgecolor=edge, lw=lw, ls=ls, zorder=z))


def txt(x, y, s, size=BS, color=INK, ha='center', va='baseline', weight='normal', z=6, **kw):
    t = ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, fontweight=weight, zorder=z, **kw)
    TEXTS.append(t)
    return t


def width(s, size, weight='normal'):
    t = ax.text(-900, -900, s, fontsize=size, fontweight=weight)
    wd = t.get_window_extent(renderer=REND).width * 72 / DPI
    t.remove()
    return wd


def arrow(p, q, col=FLOW, lw=LW_THIN, ms=9, z=7, conn='arc3,rad=0', ls='-', head=(0.5, 0.28)):
    style = mpl.patches.ArrowStyle('-|>', head_length=head[0], head_width=head[1])
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, color=col, lw=lw, zorder=z,
                                 connectionstyle=conn, shrinkA=0, shrinkB=0, linestyle=ls, capstyle='butt',
                                 joinstyle='miter'))


def panel(x, y, w, h, col, title, sub, badge=None):
    """Rounded panel: tinted fill, colored border, a bold colored title (after an optional step badge) and a
    gray parenthetical subtitle below it."""
    c = C[col]
    rbox(x, y, w, h, c['edge'], c['fill'], lw=LW_PANEL, r=6.0, z=1)
    tb = y + h - 19.0                                 # title baseline
    tx = x + 9.0
    if badge is not None:
        ax.add_patch(Circle((x + 16.5, tb + 4.7), 7.6, facecolor=c['edge'], edgecolor='none', zorder=5))
        txt(x + 16.5, tb + 4.7, badge, size=10.5, color='white', weight='bold', va='center_baseline')
        tx = x + 28.5
    txt(tx, tb, title, size=TS, color=c['title'], ha='left', weight='bold')
    txt(x + 9.0, tb - 15.0, sub, size=SS, color=SUB, ha='left')


def tile(xc, yc, rows, cols, col, cell, label=None, dims=None, label_y=None, dims_y=None, phase=0):
    """Matrix glyph: a checkered grid of rows x cols cells centered at (xc, yc), with its symbol above and its
    dimensions below at the common baselines label_y and dims_y of the row."""
    c = C[col]
    w, h = cols * cell, rows * cell
    x0, y0 = xc - w / 2, yc - h / 2
    for i in range(rows):
        for j in range(cols):
            ax.add_patch(Rectangle((x0 + j * cell, y0 + h - (i + 1) * cell), cell, cell,
                                   facecolor=c['d'] if (i + j + phase) % 2 == 0 else c['l'],
                                   edgecolor='white', lw=0.5, zorder=3))
    ax.add_patch(Rectangle((x0, y0), w, h, fill=False, edgecolor=c['edge'], lw=LW_TILE, zorder=4))
    if label:
        txt(xc, label_y, label, size=LS)
    if dims:
        txt(xc, dims_y, dims, size=DS, color=SUB)


def glyph_row(x, w, items, gap):
    """Centers of items of the given widths, laid out left to right with a fixed gap, centered in [x, x + w]."""
    total = sum(items) + gap * (len(items) - 1)
    left = x + (w - total) / 2
    out = []
    for it in items:
        out.append(left + it / 2)
        left += it + gap
    return out


def formula_box(x, y, w, h, col, rows, base, size=FS):
    """White box with a light border in the panel color; rows centered at the given baselines."""
    rbox(x, y, w, h, C[col]['soft'], '#ffffff', lw=LW_BOX, r=4.0, z=2)
    for s, b in zip(rows, base):
        txt(x + w / 2, b, s, size=size)


def ball(cx, cy, r, rings=(0.42, 0.68, 0.87), fill=BALL_FILL):
    ax.add_patch(Circle((cx, cy), r, facecolor=fill, edgecolor=BALL_EDGE, lw=1.2, zorder=3))
    for rr in rings:
        ax.add_patch(Circle((cx, cy), r * rr, fill=False, edgecolor=RING, lw=0.6, ls=(0, (2.4, 1.8)), zorder=3))


def dot(p, col=INK, r=2.0, z=8):
    ax.add_patch(Circle(p, r, color=col, zorder=z))


def check(cx, cy, r=3.4):
    """A green disc with a white check mark."""
    ax.add_patch(Circle((cx, cy), r, color=C['green']['edge'], zorder=5))
    ax.plot([cx - 0.50 * r, cx - 0.12 * r, cx + 0.55 * r], [cy + 0.02 * r, cy - 0.38 * r, cy + 0.45 * r],
            color='white', lw=1.0, solid_capstyle='round', solid_joinstyle='round', zorder=6)


# ====================================================================================== top row: the update
TY, TH = 170.0, 162.0                 # bottom and height of the top panels
GAP = 15.0                            # between the panels of the top row (room for the flow arrows)
PW = [137.0, 143.0, 160.0, 126.0, 164.0]
X0 = (W - sum(PW) - GAP * (len(PW) - 1)) / 2
PX = [X0 + sum(PW[:k]) + GAP * k for k in range(len(PW))]
YC = TY + 89.0                        # center line of the matrix glyphs and of the flow arrows
LAB_Y = YC + 18.8                     # baseline of the matrix symbols
DIM_Y = YC - 23.2                     # baseline of the dimension labels
BOX_Y, BOX_H = TY + 7.0, 54.0         # formula boxes
ROWS3 = [BOX_Y + 38.5, BOX_Y + 23.0, BOX_Y + 7.5]    # formula baselines, the same in every top panel
CELL = 4.4                            # cell of the matrix glyphs (m = 6, n = 4 cells)
OPS = 13.0                            # font size of the operators between glyphs

# panel 0: the contractive weight and its square-root factors
x, w = PX[0], PW[0]
panel(x, TY, w, TH, 'blue', 'Contractive weight', '(current iterate)')
cw, ca, cp, cq = glyph_row(x, w, [4 * CELL, 22.0, 6 * CELL, 4 * CELL], 7.0)
tile(cw, YC, 6, 4, 'blue', CELL, '$\\hat W_t$', '$m\\times n$', LAB_Y, DIM_Y)
arrow((ca - 11.0, YC), (ca + 11.0, YC), col=C['green']['edge'], lw=LW_THIN, ms=8)
txt(ca, YC + 4.0, 'SVD', size=DS, color=SUB)
tile(cp, YC, 6, 6, 'green', CELL, '$P_t^{1/2}$', '$m\\times m$', LAB_Y, DIM_Y, phase=1)
tile(cq, YC, 4, 4, 'green', CELL, '$Q_t^{1/2}$', '$n\\times n$', LAB_Y, DIM_Y, phase=1)
formula_box(x + 8, BOX_Y, w - 16, BOX_H, 'blue', [
    '$\\hat W_t=W_t/\\rho$',
    '$P_t=I-\\hat W_t\\hat W_t^{\\top}$',
    '$Q_t=I-\\hat W_t^{\\top}\\hat W_t$'], ROWS3)

# panel 1: the chart gradient
x, w = PX[1], PW[1]
panel(x, TY, w, TH, 'orange', 'Chart gradient', '(Möbius chart at $\\hat W_t$)', badge='1')
c1 = 3.6
pos = glyph_row(x, w, [6 * c1, 9, 4 * c1, 9, 4 * c1, 9, 4 * c1], 5.0)
tile(pos[0], YC, 6, 6, 'green', c1, '$P_t^{1/2}$', None, LAB_Y, phase=1)
txt(pos[1], YC, '$\\times$', size=OPS, va='center_baseline')
tile(pos[2], YC, 6, 4, 'orange', c1, '$G_t$', '$m\\times n$', LAB_Y, DIM_Y)
txt(pos[3], YC, '$\\times$', size=OPS, va='center_baseline')
tile(pos[4], YC, 4, 4, 'green', c1, '$Q_t^{1/2}$', None, LAB_Y, phase=1)
txt(pos[5], YC, '$=$', size=OPS, va='center_baseline')
tile(pos[6], YC, 6, 4, 'orange', c1, '$\\xi_t$', '$m\\times n$', LAB_Y, DIM_Y, phase=1)
formula_box(x + 8, BOX_Y, w - 16, BOX_H, 'orange', [
    '$\\xi_t=\\rho\\,P_t^{1/2}\\,G_t\\,Q_t^{1/2}$',
    '$\\Vert\\xi_t\\Vert_F=\\Vert\\mathrm{grad}\\,f(\\hat W_t)\\Vert_{\\hat W_t}$',
    'shrinks $G_t$ near the wall'], ROWS3)

# panel 2: moments in the Moebius frame
x, w = PX[2], PW[2]
panel(x, TY, w, TH, 'blue', 'Möbius-frame moments', '(first moment kept in the chart)', badge='2')
pos = glyph_row(x, w, [4 * CELL, 9, 4 * CELL, 12, 4 * CELL, 4, 9.0], 6.5)
tile(pos[0], YC, 6, 4, 'blue', CELL, '$m_{t-1}$', None, LAB_Y)
txt(pos[1], YC, '$+$', size=OPS, va='center_baseline')
tile(pos[2], YC, 6, 4, 'orange', CELL, '$\\xi_t$', None, LAB_Y, phase=1)
txt(pos[3], YC, '$\\rightarrow$', size=OPS, va='center_baseline')
tile(pos[4], YC, 6, 4, 'blue', CELL, '$m_t$', None, LAB_Y, phase=1)
txt(pos[5], YC - 4.5, '$,$', size=OPS, va='baseline')
tile(pos[6], YC, 1, 1, 'blue', 9.0, '$v_t$', 'scalar', LAB_Y, DIM_Y)
formula_box(x + 8, BOX_Y, w - 16, BOX_H, 'blue', [
    '$m_t=\\beta_1m_{t-1}+(1-\\beta_1)\\,\\xi_t$',
    '$v_t=\\beta_2v_{t-1}+(1-\\beta_2)\\,\\Vert\\xi_t\\Vert_F^2/N$',
    '$u_t=\\hat m_t\\,/\\,(\\sqrt{\\hat v_t}+ϵ)$'], ROWS3)

# panel 3: geodesic step at the origin
x, w = PX[3], PW[3]
panel(x, TY, w, TH, 'purple', 'Geodesic step', '(exact, at the origin)', badge='3')
cx, cy, r = x + 54.0, YC + 0.5, 24.5
ball(cx, cy, r)
dot((cx, cy))
txt(cx - 6.0, cy - 11.5, '$0$', size=LS, bbox=dict(boxstyle='round,pad=0.1', fc=BALL_FILL, ec='none'))
arrow((cx, cy), (cx + 15.0, cy + 11.5), col=C['purple']['edge'], lw=1.6, ms=10)
txt(cx + r + 7.0, cy + 4.0, '$Z_t$', size=LS, color=C['purple']['title'], ha='left')
formula_box(x + 8, BOX_Y, w - 16, BOX_H, 'purple', [
    '$u_t=U\\Sigma V^{\\top}$',
    '$Z_t=\\mathrm{Exp}_0(-\\eta_tu_t)$',
    '$=-U\\tanh(\\eta_t\\Sigma)\\,V^{\\top}$'], ROWS3)

# panel 4: Moebius addition back to the current point
x, w = PX[4], PW[4]
panel(x, TY, w, TH, 'purple', 'Möbius addition', '(back to the current point)', badge='4')
cx, cy, r = x + 70.0, YC + 0.5, 24.5
ball(cx, cy, r)
pa, pb = (cx - 13.0, cy - 6.0), (cx + 11.0, cy + 8.0)
dot(pa); dot(pb, C['purple']['edge'])
arrow(pa, (pb[0] - 2.0, pb[1] - 0.3), col=C['purple']['edge'], lw=1.6, ms=10, conn='arc3,rad=-0.45')
txt(cx - r - 7.0, cy - 13.5, '$\\hat W_t$', size=LS, ha='right')
ax.plot([pa[0] - 2.2, cx - r - 6.0], [pa[1], cy - 9.0], color=INK, lw=0.6, zorder=7)
txt(cx + r + 7.0, cy + 4.0, '$\\hat W_{t+1}$', size=LS, color=C['purple']['title'], ha='left')
ax.plot([pb[0] + 2.2, cx + r + 6.0], [pb[1], cy + 7.5], color=C['purple']['edge'], lw=0.6, zorder=7)
formula_box(x + 8, BOX_Y, w - 16, BOX_H, 'purple', [
    '$\\hat W_{t+1}=\\hat W_t\\oplus Z_t$',
    '$=\\hat W_t+P_t^{1/2}Z_t(I+\\hat W_t^{\\top}Z_t)^{-1}Q_t^{1/2}$',
    '$W_{t+1}=\\rho\\,\\hat W_{t+1}$'], ROWS3)

# flow arrows between the top panels
for k in range(4):
    x0, x1 = PX[k] + PW[k], PX[k + 1]
    arrow((x0 + 1.5, YC), (x1 - 1.5, YC), col=FLOW, lw=LW_FLOW, ms=13, head=(0.55, 0.32))

# ====================================================================================== bottom row
BY, BH = 35.5, 123.5
BW = [264.0, 240.0, 256.0]
BGAP = (PX[4] + PW[4] - PX[0] - sum(BW)) / 2
BX = [PX[0], PX[0] + BW[0] + BGAP, PX[0] + BW[0] + BW[1] + 2 * BGAP]
BOXB = (BY + 6.5, 73.0)               # inner boxes of the bottom panels: y and height
ROWSB = [BY + 63.25, BY + 47.75, BY + 32.25, BY + 16.75]   # four baselines, the same in both boxes

# B1: why the geometry of the matrix ball
x, w = BX[0], BW[0]
panel(x, BY, w, BH, 'green', 'Why this geometry', '(contractions are cross-correlations of whitened Gaussian pairs)')
R1, Y1 = 20.0, BY + 45.0
cs, cm = x + 38.0, x + 102.0
TAUS = (10.0, 100.0, 1000.0)
MU = [0.5 * np.log(2 * t - 1) for t in TAUS]                 # 1.47, 2.65, 3.80
# sigma: the edge of the disk is the wall; the rings of the timescales crowd against it (schematic radii)
ax.add_patch(Circle((cs, Y1), R1, facecolor='#ffffff', edgecolor=BALL_EDGE, lw=1.4, zorder=3))
for rr, cc in zip((0.74, 0.84, 0.92), RING_C):
    ax.add_patch(Circle((cs, Y1), R1 * rr, fill=False, edgecolor=cc, lw=0.9, zorder=4))
dot((cs, Y1), r=1.6)
# mu = artanh sigma: rings at radii proportional to mu, nearly evenly spaced; the wall is infinitely far
SC = 0.84 * R1 / MU[-1]
ax.add_patch(Circle((cm, Y1), R1, facecolor='#ffffff', edgecolor=BALL_EDGE, lw=1.0, ls=(0, (3, 2.2)), zorder=3))
for m_, cc in zip(MU, RING_C):
    ax.add_patch(Circle((cm, Y1), SC * m_, fill=False, edgecolor=cc, lw=0.9, zorder=4))
dot((cm, Y1), r=1.6)
arrow((cs + R1 + 5.0, Y1), (cm - R1 - 5.0, Y1), col=C['green']['edge'], lw=LW_THIN, ms=8)
txt(cs, Y1 + R1 + 6.5, '$\\sigma$', size=LS)
txt(cm, Y1 + R1 + 6.5, '$\\mu$', size=LS)
txt(cs, BY + 12.0, 'crowd at the wall', size=DS, color=SUB)
txt(cm, BY + 12.0, 'evenly spaced', size=DS, color=SUB)
bx = x + 136.0
formula_box(bx, BOXB[0], x + w - 8.0 - bx, BOXB[1], 'green', [
    '$\\sigma_i$: canonical correlations',
    "$\\mu_i=\\mathrm{artanh}\\,\\sigma_i$: Fisher's $z$",
    'rings: $\\tau=10,\\,10^2,\\,10^3$',
    'the wall is infinitely far'], ROWSB, size=BS)

# B2: the Moebius frame
x, w = BX[1], BW[1]
panel(x, BY, w, BH, 'blue', 'Möbius frame', '(the first moment keeps its chart coordinates)')
cx, cy, R2 = x + 38.0, BY + 54.5, 24.0
ax.add_patch(Circle((cx, cy), R2, facecolor='#ffffff', edgecolor=BALL_EDGE, lw=1.2, zorder=3))
pa, pb = (cx - 13.0, cy - 12.0), (cx + 2.5, cy + 2.0)
ax.plot([pa[0], pb[0]], [pa[1], pb[1]], color='#b8c2cc', lw=0.9, ls=(0, (1.2, 1.4)), zorder=4)
dot(pa); dot(pb)
V_, ROT = (9.6, 11.3), np.deg2rad(-64.0)
VT = (V_[0] * np.cos(ROT) - V_[1] * np.sin(ROT), V_[0] * np.sin(ROT) + V_[1] * np.cos(ROT))
arrow(pa, (pa[0] + V_[0], pa[1] + V_[1]), col=FLOW, lw=1.4, ms=8)
arrow(pb, (pb[0] + V_[0], pb[1] + V_[1]), col=FLOW, lw=1.4, ms=8)
arrow(pb, (pb[0] + VT[0], pb[1] + VT[1]), col=GRAYARROW, lw=1.3, ms=8, ls=(0, (2.2, 1.4)))
a0, a1 = np.degrees(np.arctan2(VT[1], VT[0])), np.degrees(np.arctan2(V_[1], V_[0]))
ax.add_patch(Arc(pb, 21.0, 21.0, theta1=a0 + 10, theta2=a1 - 10, color='#6b7682', lw=0.8, zorder=4))
txt(pa[0] - 3.5, pa[1] - 3.0, '$A$', size=LS, ha='right')
txt(pb[0] - 3.0, pb[1] + 3.0, '$B$', size=LS, ha='right')
for yy, col_, ls_, lab_, tcol in ((BY + 19.0, FLOW, '-', 'Möbius frame', C['blue']['title']),
                                  (BY + 8.5, GRAYARROW, (0, (2.4, 1.6)), 'transport', SUB)):
    arrow((x + 10.0, yy + 3.2), (x + 23.0, yy + 3.2), col=col_, lw=1.2, ms=7, ls=ls_)
    txt(x + 26.5, yy, lab_, size=DS, color=tcol, ha='left')
bx = x + 80.0
formula_box(bx, BOXB[0], x + w - 8.0 - bx, BOXB[1], 'blue', [
    '$\\Theta_{A\\to B}(X)=P_B^{1/2}P_A^{-1/2}XQ_A^{-1/2}Q_B^{1/2}$',
    '$\\Theta_{B\\to C}\\circ\\Theta_{A\\to B}=\\Theta_{A\\to C}$',
    'isometric and path independent',
    'no holonomy, unlike transport'], ROWSB, size=BS)

# B3: guarantees of one step
x, w = BX[2], BW[2]
panel(x, BY, w, BH, 'gray', 'Guarantees', '(proved in the paper)')
rbox(x + 8.0, BOXB[0], w - 16.0, BOXB[1], C['gray']['soft'], '#ffffff', lw=LW_BOX, r=4.0, z=2)
rows = [
    ('exact step', 'geodesic of length $\\eta_t\\Vert u_t\\Vert_F$'),
    ('always stable', '$\\Vert W_t\\Vert_2<\\rho$ for every step size'),
    ('memory control', 'each $\\tau_i$ changes by a factor $\\leq e^{2\\eta_t\\Vert u_t\\Vert_F}$'),
    ('long memories', '$O(\\log\\tau)$ sign-descent steps, not $\\Omega(\\tau)$'),
    ('convergence', '$O(T^{-1/2})$ stationarity'),
]
lab_w = max(width(a, BS) for a, _ in rows)
for k, (a, b) in enumerate(rows):
    yy = BY + 66.4 - k * 13.2
    check(x + 17.5, yy + 3.6)
    txt(x + 25.0, yy, a, size=BS, color=SUB, ha='left')
    txt(x + 25.0 + lab_w + 8.0, yy, b, size=BS, ha='left')

# leaders: each bottom panel explains a step of the top row
for xc, col in ((PX[1] + PW[1] / 2, 'green'), (PX[2] + PW[2] / 2, 'blue'), (PX[4] + PW[4] / 2, 'gray')):
    arrow((xc, BY + BH + 1.0), (xc, TY - 1.0), col=C[col]['edge'], lw=1.3, ms=8)

# ====================================================================================== next-iteration loop
LY = 24.5
xl, xr = PX[0] - 8.0, PX[4] + PW[4] + 8.0
ax.plot([PX[4] + PW[4], xr, xr, xl, xl], [YC, YC, LY, LY, YC], color=LOOP, lw=LW_LOOP, zorder=1,
        solid_joinstyle='round', solid_capstyle='butt')
arrow((xl, YC), (PX[0] - 0.5, YC), col=LOOP, lw=LW_LOOP, ms=10)
lab = 'next iteration:  $(\\hat W_t,\\,m_t,\\,v_t)\\leftarrow(\\hat W_{t+1},\\,m_t,\\,v_t)$'
lw_ = width(lab, FS)
rbox(W / 2 - lw_ / 2 - 8, LY - 7.5, lw_ + 16, 15.0, LOOP, '#ffffff', lw=LW_BOX, r=4.0, z=8)
txt(W / 2, LY - 3.6, lab, size=FS, color=C['purple']['title'], z=9)

# ====================================================================================== legend
items = [('blue', 'weight and first moment'), ('orange', 'gradient'),
         ('green', 'square-root factors $P^{1/2},Q^{1/2}$'), ('purple', 'geodesic step'), ('gray', 'guarantees')]
LG_Y = 5.0
widths = [width(s, BS) for _, s in items]
comp_w = 20 + 5 + width('computation', BS)
total = sum(10 + 5 + wd for wd in widths) + comp_w + 20 * len(items)
lx = (W - total) / 2
for (col, s), wd in zip(items, widths):
    tile(lx + 5, LG_Y + 3.6, 2, 2, col, 5.0)
    txt(lx + 15, LG_Y, s, size=BS, ha='left')
    lx += 15 + wd + 20
arrow((lx, LG_Y + 3.6), (lx + 20, LG_Y + 3.6), col=FLOW, lw=LW_FLOW * 0.75, ms=10, head=(0.55, 0.32))
txt(lx + 25, LG_Y, 'computation', size=BS, ha='left')


# ====================================================================================== checks and output
def qa():
    """Report text that leaves the canvas or overlaps other text."""
    fig.canvas.draw()
    boxes = []
    for t in TEXTS:
        bb = t.get_window_extent(renderer=REND)
        boxes.append((t.get_text(), bb))
        if bb.x0 < 0 or bb.y0 < 0 or bb.x1 > W * DPI / 72 or bb.y1 > H * DPI / 72:
            print('outside the canvas:', t.get_text())
    for (s1, b1), (s2, b2) in itertools.combinations(boxes, 2):
        if b1.overlaps(b2):
            print('overlap:', repr(s1), '|', repr(s2))


qa()
fig.savefig(OUT, dpi=DPI, metadata={'Software': None})
print('saved', os.path.relpath(OUT, ROOT))

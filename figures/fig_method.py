"""Figure 1 (overview of BALM): writes figures/out/fig_method.tex (TikZ) and compiles it to
figures/out/fig_method.pdf. Needs pdflatex with TikZ and the helvet package (any TeX Live or MacTeX).

Top row: one iteration on a contractive weight (current iterate, (1) chart gradient, (2) moments in the Moebius
frame, (3) geodesic step at the origin, (4) Moebius addition), with the next-iteration loop.
Bottom row: (a) memory coordinates mu = artanh(sigma), plotted exactly; (b) the Moebius frame against parallel
transport around a geodesic triangle (exact holonomy); (c) geodesic steps of growing length against a Euclidean
step of the same length.
The disks are the exact two-dimensional slice {aI + bJ} of the matrix ball, a Poincare disk with metric
2|dw|^2/(1-|w|^2)^2 (curvature -2): geodesics are circular arcs orthogonal to the boundary, Moebius addition is
(a + z)/(1 + conj(a) z), and the dotted rings are at equal geodesic distances from the center.

    python figures/fig_method.py                  # writes figures/out/fig_method.pdf
    python figures/fig_method.py --no-compile     # writes only the TikZ source
"""
import cmath, math, os, random, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = []
def e(s): OUT.append(s)
def f(x): return f'{x:.2f}'

# ---------------------------------------------------------------- palette: (tile dark, tile light, stroke, panel bg)
COL = {
    'blue':   ('3F76BA', 'BBD2EE', '2B5A97', 'F0F5FB'),
    'orange': ('E4893B', 'F8D6B6', 'B5621B', 'FDF5EC'),
    'green':  ('3E9A66', 'C2E4CD', '29784B', 'EEF7F1'),
    'purple': ('8463BC', 'DACEF0', '5E4396', 'F5F1FB'),
    'gray':   ('8A8F98', 'DCDFE4', '5C616A', 'F5F6F8'),
}
RED = 'C0392B'

def tile(x, y, rows, cols, cell, scheme, seed, density=0.40):
    """Matrix glyph with bottom-left corner (x, y)."""
    dark, light, stroke, _ = COL[scheme]
    rng = random.Random(seed)
    w, h = cols * cell, rows * cell
    for i in range(rows):
        for j in range(cols):
            c = dark if rng.random() < density else light
            e(rf'\fill[fill=c{c}] ({f(x + j * cell)},{f(y + h - (i + 1) * cell)}) rectangle ++({f(cell)},{f(cell)});')
    for j in range(1, cols):
        e(rf'\draw[white, line width=0.5pt] ({f(x + j * cell)},{f(y)}) -- ++(0,{f(h)});')
    for i in range(1, rows):
        e(rf'\draw[white, line width=0.5pt] ({f(x)},{f(y + i * cell)}) -- ++({f(w)},0);')
    e(rf'\draw[c{stroke}, line width=0.55pt] ({f(x)},{f(y)}) rectangle ++({f(w)},{f(h)});')
    return w, h

def panel(x, y, w, h, scheme, title, sub=None, badge=None):
    _, _, stroke, bg = COL[scheme]
    e(rf'\draw[panel, draw=c{stroke}, fill=c{bg}] ({f(x)},{f(y)}) rectangle ++({f(w)},{f(h)});')
    tx, ty = x + 5.5, y + h - 9.4
    if badge is not None:
        e(rf'\node[badge, fill=c{stroke}] at ({f(x + 10.0)},{f(ty + 2.55)}) {{{badge}}};')
        tx = x + 17.4
    e(rf'\node[ttl, text=c{stroke}] (T) at ({f(tx)},{f(ty)}) {{{title}}};')
    if sub:
        e(rf'\node[sub, anchor=base west] at ([xshift=2.4pt]T.base east) {{{sub}}};')

def fbox(x, y, w, h, scheme):
    _, _, stroke, _ = COL[scheme]
    e(rf'\draw[fbox, draw=c{stroke}!50] ({f(x)},{f(y)}) rectangle ++({f(w)},{f(h)});')

def text(x, y, s, style='lab', anchor='center', extra=''):
    e(rf'\node[{style}, anchor={anchor}{extra}] at ({f(x)},{f(y)}) {{{s}}};')

def dot(x, y, color='black', r=1.25):
    e(rf'\fill[{color}] ({f(x)},{f(y)}) circle ({f(r)});')

# ---------------------------------------------------------------- Poincare-disk helpers (unit-disk coordinates)
def mobius_add(a, z):
    return (a + z) / (1 + a.conjugate() * z)

def geodesic_points(p, q, n=80):
    """The geodesic from p to q: the image of the segment [0, phi_p(q)] under z -> p (+) z."""
    zq = (q - p) / (1 - p.conjugate() * q)
    return [mobius_add(p, zq * k / n) for k in range(n + 1)]

def ring_radii(d0=0.55, k=7):
    # metric 2|dw|^2/(1-|w|^2)^2: d(0, r) = sqrt(2) artanh r
    return [math.tanh(i * d0 / math.sqrt(2)) for i in range(1, k + 1)]

def disk(cx, cy, R, scheme='purple', rings=True):
    _, light, stroke, _ = COL[scheme]
    e(rf'\shade[inner color=white, outer color=c{light}!80] ({f(cx)},{f(cy)}) circle ({f(R)});')
    if rings:
        for r in ring_radii():
            e(rf'\draw[c{stroke}!30, line width=0.3pt, dash pattern=on 0.9pt off 0.9pt] ({f(cx)},{f(cy)}) circle ({f(R * r)});')
    e(rf'\draw[c{stroke}, line width=0.95pt] ({f(cx)},{f(cy)}) circle ({f(R)});')

def path_pts(pts, cx, cy, R):
    return ' -- '.join(f'({f(cx + R * p.real)},{f(cy + R * p.imag)})' for p in pts)

def tangent(p, q):
    pts = geodesic_points(p, q, 600)
    d = pts[1] - pts[0]
    return d / abs(d)

# ================================================================ canvas
WIDTH, HEIGHT = 487.8, 214.0
e(r'\begin{tikzpicture}[x=1pt, y=1pt]')
e(rf'\useasboundingbox (0,0) rectangle ({f(WIDTH)},{f(HEIGHT)});')

# ---------------------------------------------------------------- top row: one iteration
TY, TH = 111.5, 101.5
PW = [68.0, 101.0, 121.0, 85.0, 85.0]
GAP = (WIDTH - 1.6 - sum(PW)) / 4
PX = [0.8]
for w in PW[:-1]:
    PX.append(PX[-1] + w + GAP)
CELL = 4.0
ROWS = 5
TILE_Y = TY + 48.5               # bottom of the 5-row tiles
TILE_H = ROWS * CELL
LAB_Y = TILE_Y + TILE_H + 7.0    # symbols above the tiles
DIM_Y = TILE_Y - 5.0             # shapes below the tiles
MID_Y = TILE_Y + TILE_H / 2
FB_Y, FB_H = TY + 5.0, 31.0      # formula boxes
F1_Y, F2_Y = FB_Y + 21.6, FB_Y + 9.2

# P0: the current iterate
x0, w0 = PX[0], PW[0]
panel(x0, TY, w0, TH, 'blue', 'Current iterate')
tx = x0 + 9.0
tw, th = tile(tx, TILE_Y, ROWS, 4, CELL, 'blue', 3)
text(tx + tw / 2, LAB_Y, r'$W_t$')
text(tx + tw / 2, DIM_Y, r'$m\times n$', 'dim')
sx = tx + tw + 9.5
SV = [0.97, 0.90, 0.72, 0.50]
for i, sv in enumerate(SV):
    e(rf'\fill[c{COL["blue"][0]}] ({f(sx + i * 6.4)},{f(TILE_Y)}) rectangle ++(4.4,{f(sv * th)});')
e(rf'\draw[c{RED}, line width=0.6pt, dash pattern=on 1.7pt off 1.1pt] ({f(sx - 2.0)},{f(TILE_Y + th)}) -- ++(29.6,0);')
e(rf'\draw[black!45, line width=0.45pt] ({f(sx - 2.0)},{f(TILE_Y)}) -- ++(29.6,0);')
text(sx + 12.4, LAB_Y, r'$\sigma_i(W_t)$')
text(sx + 12.4, DIM_Y, r'wall at $1$', 'dimsf')
fbox(x0 + 4.5, FB_Y, w0 - 9.0, FB_H, 'blue')
text(x0 + w0 / 2, F1_Y, r'$P_t=I-W_tW_t^{\top}$', 'fm')
text(x0 + w0 / 2, F2_Y, r'$Q_t=I-W_t^{\top}W_t$', 'fm')

# P1: chart gradient
x1, w1 = PX[1], PW[1]
panel(x1, TY, w1, TH, 'orange', 'Chart gradient', badge=1)
spec1 = [(5, 5, 'green', 11, r'$P_t^{1/2}$', r'$m\times m$', r'$\times$'),
         (5, 4, 'orange', 12, r'$G_t$', r'$m\times n$', r'$\times$'),
         (4, 4, 'green', 13, r'$Q_t^{1/2}$', r'$n\times n$', r'$=$'),
         (5, 4, 'orange', 14, r'$\xi_t$', r'$m\times n$', None)]
OPW = 8.6
total = sum(c * CELL for _, c, *_ in spec1) + OPW * 3
xx = x1 + (w1 - total) / 2
for (rows, cols, scheme, seed, lab, dims, op) in spec1:
    tw, th = tile(xx, TILE_Y + (ROWS - rows) * CELL / 2, rows, cols, CELL, scheme, seed)
    text(xx + tw / 2, LAB_Y, lab)
    text(xx + tw / 2, DIM_Y, dims, 'dim')
    xx += tw
    if op:
        text(xx + OPW / 2, MID_Y, op, 'op')
        xx += OPW
fbox(x1 + 4.5, FB_Y, w1 - 9.0, FB_H, 'orange')
text(x1 + w1 / 2, F1_Y, r'$G_t=\nabla_W\ell(W_t;\zeta_t)$', 'fm')
text(x1 + w1 / 2, F2_Y, r'$\xi_t=P_t^{1/2}\,G_t\,Q_t^{1/2}$', 'fm')

# P2: moments in the Moebius frame
x2, w2 = PX[2], PW[2]
panel(x2, TY, w2, TH, 'blue', 'M\\"obius-frame moments', badge=2)
parts = [('coef', r'$\beta_1$', 8.6), ('tile', ('blue', 21, r'$m_{t-1}$'), 4 * CELL), ('op', r'$+$', 8.6),
         ('coef', r'$(1{-}\beta_1)$', 23.0), ('tile', ('orange', 14, r'$\xi_t$'), 4 * CELL), ('op', r'$=$', 8.6),
         ('tile', ('blue', 23, r'$m_t$'), 4 * CELL), ('sp', None, 7.0), ('v', None, 6.4)]
total = sum(w for *_, w in parts)
xx = x2 + (w2 - total) / 2
for kind, val, w in parts:
    if kind == 'coef':
        text(xx + w / 2, MID_Y, val, 'coef')
    elif kind == 'op':
        text(xx + w / 2, MID_Y, val, 'op')
    elif kind == 'tile':
        scheme, seed, lab = val
        tile(xx, TILE_Y, ROWS, 4, CELL, scheme, seed)
        text(xx + w / 2, LAB_Y, lab)
        text(xx + w / 2, DIM_Y, r'$m\times n$', 'dim')
    elif kind == 'v':
        e(rf'\fill[c{COL["blue"][0]}] ({f(xx)},{f(MID_Y - 3.2)}) rectangle ++(6.4,6.4);')
        e(rf'\draw[c{COL["blue"][2]}, line width=0.55pt] ({f(xx)},{f(MID_Y - 3.2)}) rectangle ++(6.4,6.4);')
        text(xx + 3.2, LAB_Y, r'$v_t$')
        text(xx + 3.2, DIM_Y, r'$1\times1$', 'dim')
    xx += w
fbox(x2 + 4.5, FB_Y, w2 - 9.0, FB_H, 'blue')
text(x2 + w2 / 2, F1_Y, r'$v_t=\beta_2v_{t-1}+(1-\beta_2)\,\|\xi_t\|_F^2/N$', 'fm')
text(x2 + w2 / 2, F2_Y, r'$u_t=\hat m_t/(\sqrt{\hat v_t}+\epsilon)$', 'fm')

# P3: geodesic step at the origin
x3, w3 = PX[3], PW[3]
panel(x3, TY, w3, TH, 'purple', 'Geodesic step', badge=3)
R3 = 22.0
cx3, cy3 = x3 + w3 / 2, MID_Y + 1.6
disk(cx3, cy3, R3)
z3 = cmath.rect(0.80, math.radians(32))
e(rf'\draw[gstep] ({f(cx3)},{f(cy3)}) -- ({f(cx3 + R3 * z3.real)},{f(cy3 + R3 * z3.imag)});')
dot(cx3, cy3)
text(cx3 - 1.4, cy3 - 5.4, r'$0$')
dot(cx3 + R3 * z3.real, cy3 + R3 * z3.imag, f'c{COL["purple"][2]}')
text(cx3 + R3 * z3.real + 1.0, cy3 + R3 * z3.imag - 7.0, r'$Z_t$')
fbox(x3 + 4.5, FB_Y, w3 - 9.0, FB_H, 'purple')
text(x3 + w3 / 2, (F1_Y + F2_Y) / 2, r'$\begin{aligned}Z_t&=\mathrm{Exp}_0(-\eta_tu_t)\\[1.2pt]&=-U\tanh(\eta_t\Sigma)V^{\top}\end{aligned}$', 'fm')

# P4: Moebius addition
x4, w4 = PX[4], PW[4]
panel(x4, TY, w4, TH, 'purple', 'M\\"obius addition', badge=4)
R4 = 22.0
cx4, cy4 = x4 + w4 / 2, cy3
disk(cx4, cy4, R4)
a4 = cmath.rect(0.52, math.radians(232))
q4 = mobius_add(a4, z3)
e(rf'\draw[gstep] {path_pts(geodesic_points(a4, q4), cx4, cy4, R4)};')
dot(cx4 + R4 * a4.real, cy4 + R4 * a4.imag)
dot(cx4 + R4 * q4.real, cy4 + R4 * q4.imag, f'c{COL["purple"][2]}')
text(cx4 + R4 * a4.real - 0.5, cy4 + R4 * a4.imag - 6.4, r'$W_t$')
text(cx4 + R4 * q4.real - 2.0, cy4 + R4 * q4.imag + 6.6, r'$W_{t+1}$')
fbox(x4 + 4.5, FB_Y, w4 - 9.0, FB_H, 'purple')
text(x4 + w4 / 2, F1_Y, r'$W_{t+1}=W_t\oplus Z_t$', 'fm')
text(x4 + w4 / 2, F2_Y, r'$d(W_t,W_{t+1})=\eta_t\|u_t\|_F$', 'fm')

# arrows between the top panels
for k in range(4):
    e(rf'\draw[arr] ({f(PX[k] + PW[k] + 0.5)},{f(MID_Y)}) -- ({f(PX[k + 1] - 0.5)},{f(MID_Y)});')

# next-iteration loop in the gap between the rows
LY = 105.2
c_loop = 'c' + COL['purple'][2]
e(rf'\draw[{c_loop}, line width=0.75pt, -{{Stealth[length=3.6pt,width=3.0pt]}}, rounded corners=3pt] '
  rf'({f(PX[4] + PW[4] / 2)},{f(TY)}) -- ({f(PX[4] + PW[4] / 2)},{f(LY)}) -- ({f(PX[0] + PW[0] / 2)},{f(LY)}) -- ({f(PX[0] + PW[0] / 2)},{f(TY)});')
e(rf'\node[loop] at ({f((PX[0] + PX[4] + PW[4]) / 2)},{f(LY)}) {{next iteration:\ \ $(W_t,\,m_{{t-1}},\,v_{{t-1}})\leftarrow(W_{{t+1}},\,m_t,\,v_t)$}};')

# ---------------------------------------------------------------- bottom row: why the geometry helps
BY, BH = 15.0, 84.5
BW = [163.0, 158.0, 158.0]
BGAP = (WIDTH - 1.6 - sum(BW)) / 2
BX = [0.8, 0.8 + BW[0] + BGAP, 0.8 + BW[0] + BW[1] + 2 * BGAP]
BOX_W = 74.0                     # formula boxes of the bottom row
BOX_Y, BOX_H = BY + 6.0, BH - 23.0

# (a) memory coordinates: the exact curve mu = artanh(sigma)
xa, wa = BX[0], BW[0]
panel(xa, BY, wa, BH, 'blue', '(a) Memory coordinates', sub="Fisher's $z$ of each $\\sigma_i$")
ox, oy = xa + 27.0, BY + 14.5            # origin of the plot
SX, SY = 46.0, 10.4                      # pt per unit of sigma, pt per unit of mu
MU_TOP = 4.15
c_dark, c_light, c_stroke, _ = COL['blue']
taus = [2, 10, 100, 1000]
tau_lab = {2: r'$\tau{=}2$', 10: r'$10$', 100: r'$10^2$', 1000: r'$10^3$'}
shade = ['9DBDE6', '6E9DD6', '4680C4', '2B5A97']
# guides: from each point to both axes
for t, c in zip(taus, shade):
    sv = 1 - 1 / t; mv = math.atanh(sv)
    px, py = ox + SX * sv, oy + SY * mv
    e(rf'\draw[c{c}, line width=0.45pt, dash pattern=on 1.0pt off 1.0pt] ({f(ox)},{f(py)}) -- ({f(px)},{f(py)}) -- ({f(px)},{f(oy)});')
# the wall sigma = 1
e(rf'\draw[c{RED}, line width=0.6pt, dash pattern=on 1.7pt off 1.1pt] ({f(ox + SX)},{f(oy)}) -- ({f(ox + SX)},{f(oy + SY * MU_TOP)});')
# the curve
pts = []
for k in range(0, 241):
    sv = 0.9993 * (1 - (1 - k / 240) ** 2.2) if k < 240 else 0.9993
    pts.append((ox + SX * sv, oy + SY * math.atanh(sv)))
pts = [p for p in pts if p[1] <= oy + SY * MU_TOP]
e(rf'\draw[c{c_stroke}, line width=1.05pt] ' + ' -- '.join(f'({f(x)},{f(y)})' for x, y in pts) + ';')
# axes
e(rf'\draw[axis, -{{Stealth[length=2.8pt,width=2.4pt]}}] ({f(ox)},{f(oy)}) -- ({f(ox + SX + 6.5)},{f(oy)});')
e(rf'\draw[axis, -{{Stealth[length=2.8pt,width=2.4pt]}}] ({f(ox)},{f(oy)}) -- ({f(ox)},{f(oy + SY * MU_TOP + 3.5)});')
for t, c in zip(taus, shade):
    sv = 1 - 1 / t; mv = math.atanh(sv)
    px, py = ox + SX * sv, oy + SY * mv
    e(rf'\fill[c{c}] ({f(px)},{f(py)}) circle (1.45);')
    e(rf'\draw[black!60, line width=0.4pt] ({f(ox - 1.6)},{f(py)}) -- ({f(ox)},{f(py)});')
    text(ox - 2.6, py, tau_lab[t], 'tick', anchor='east')
text(ox + SX + 7.0, oy + 0.4, r'$\sigma$', 'lab', anchor='west')
text(ox, oy + SY * MU_TOP + 8.4, r'$\mu$', 'lab')
text(ox, oy - 4.6, r'$0$', 'tick')
text(ox + SX, oy - 4.6, r'$1$', 'tick')
text(ox + SX * 0.5, oy - 4.6, r'$\tfrac12$', 'tick')
fb_ax = xa + wa - BOX_W - 5.0 + 3.0
fbox(fb_ax, BOX_Y, BOX_W - 3.0, BOX_H, 'blue')
cxa = fb_ax + (BOX_W - 3.0) / 2
text(cxa, BOX_Y + BOX_H - 17.0, r'$\begin{aligned}\mu_i&=\operatorname{artanh}\sigma_i\\[2.4pt]&=\tfrac12\log(2\tau_i-1)\end{aligned}$', 'fm')
text(cxa, BOX_Y + 17.5, r'$d(0,W)=\|\mu(W)\|_2$', 'fm')
text(cxa, BOX_Y + 6.6, r'the wall is at $\mu=\infty$', 'note')

# (b) Moebius frame vs. parallel transport around a geodesic triangle
xb, wb = BX[1], BW[1]
panel(xb, BY, wb, BH, 'blue', '(b) Path-independent momentum')
Rb = 28.5
cxb, cyb = xb + 39.0, BY + 35.5
disk(cxb, cyb, Rb, 'blue', rings=False)
A = complex(-0.50, -0.30); B = complex(0.52, -0.32); C = complex(0.04, 0.56)
for p, q in [(A, B), (B, C), (C, A)]:
    e(rf'\draw[c{COL["gray"][2]}, line width=0.7pt] {path_pts(geodesic_points(p, q), cxb, cyb, Rb)};')
def angle_at(p, q, r):
    return abs(cmath.phase(tangent(p, r) / tangent(p, q)))
alpha, beta, gamma = angle_at(A, B, C), angle_at(B, C, A), angle_at(C, A, B)
hol = math.pi - (alpha + beta + gamma)    # rotation of parallel transport around the loop (curvature -2)
# small arrowheads that show the direction of the loop
for p, q in [(A, B), (B, C), (C, A)]:
    g = geodesic_points(p, q, 80)
    m0, m1 = g[38], g[44]
    e(rf'\draw[c{COL["gray"][2]}, line width=0.7pt, -{{Stealth[length=2.6pt,width=2.4pt]}}] '
      rf'({f(cxb + Rb * m0.real)},{f(cyb + Rb * m0.imag)}) -- ({f(cxb + Rb * m1.real)},{f(cyb + Rb * m1.imag)});')
for p, lab, dx, dy in [(A, r'$W$', -5.4, -3.2), (B, r"$W'$", 5.8, -3.4), (C, r"$W''$", 0.6, 5.6)]:
    dot(cxb + Rb * p.real, cyb + Rb * p.imag, f'c{COL["gray"][2]}', 1.15)
    text(cxb + Rb * p.real + dx, cyb + Rb * p.imag + dy, lab)
tAB, tAC = tangent(A, B), tangent(A, C)
bis = (tAB + tAC) / abs(tAB + tAC)          # bisector of the corner at W
vT = bis                                     # momentum after the loop under parallel transport
v0 = vT * cmath.rect(1.0, hol)               # momentum kept by the Moebius frame
L = 15.5
ax, ay = cxb + Rb * A.real, cyb + Rb * A.imag
e(rf'\draw[mom, c{COL["gray"][0]}, dash pattern=on 1.9pt off 1.1pt] ({f(ax)},{f(ay)}) -- ++({f(L * vT.real)},{f(L * vT.imag)});')
e(rf'\draw[mom, c{COL["blue"][2]}] ({f(ax)},{f(ay)}) -- ++({f(L * v0.real)},{f(L * v0.imag)});')
a0, a1 = math.degrees(cmath.phase(vT)), math.degrees(cmath.phase(v0))
e(rf'\draw[c{RED}, line width=0.55pt] ([shift=({f(a0)}:9.0)]{f(ax)},{f(ay)}) arc ({f(a0)}:{f(a1)}:9.0);')
fb_bx = xb + wb - BOX_W - 5.0
fbox(fb_bx, BOX_Y, BOX_W, BOX_H, 'blue')
cxbx = fb_bx + BOX_W / 2
text(cxbx, BOX_Y + BOX_H - 8.0, r'\textcolor{c2B5A97}{\textbf{M\"obius frame} (BALM)}', 'note')
text(cxbx, BOX_Y + BOX_H - 19.0, r"$\Theta_{W'\to W''}\circ\Theta_{W\to W'}$", 'fm')
text(cxbx, BOX_Y + BOX_H - 29.5, r"$=\Theta_{W\to W''}$", 'fm')
text(cxbx, BOX_Y + 17.0, r'\textcolor{c5C616A}{\textbf{parallel transport}}', 'note')
text(cxbx, BOX_Y + 6.8, r'\textcolor{c' + RED + r'}{turns by the holonomy}', 'note')

# (c) geodesic steps of growing length against a Euclidean step
xc, wc = BX[2], BW[2]
panel(xc, BY, wc, BH, 'purple', '(c) Stable for every step size')
Rc = 28.5
cxc, cyc = xc + 39.0, BY + 35.5
disk(cxc, cyc, Rc)
a = cmath.rect(0.52, math.radians(228))
direction = cmath.rect(1.0, math.radians(24))
lengths = [0.5, 1.0, 2.0, 3.0]                  # chart lengths of the geodesic steps
ends = [mobius_add(a, math.tanh(h / math.sqrt(2)) * direction) for h in lengths]
# a Euclidean step of length 1.8 (Frobenius length of aI+bJ is sqrt(2)|w|): it leaves where |a + t d| = 1
bq = (a.conjugate() * direction).real
t_exit = -bq + math.sqrt(bq * bq - (abs(a) ** 2 - 1))
tcross = a + t_exit * direction
eu = a + (t_exit + 0.17) * direction
e(rf'\draw[c{COL["gray"][2]}, line width=0.7pt, dash pattern=on 2.0pt off 1.2pt, -{{Stealth[length=3.0pt,width=2.5pt]}}] '
  rf'({f(cxc + Rc * a.real)},{f(cyc + Rc * a.imag)}) -- ({f(cxc + Rc * eu.real)},{f(cyc + Rc * eu.imag)});')
e(rf'\draw[gstep] {path_pts(geodesic_points(a, ends[-1]), cxc, cyc, Rc)};')
for k, q in enumerate(ends[:-1]):
    e(rf'\filldraw[fill=white, draw=c{COL["purple"][2]}, line width=0.6pt] ({f(cxc + Rc * q.real)},{f(cyc + Rc * q.imag)}) circle (1.45);')
cxx, cyy = cxc + Rc * tcross.real, cyc + Rc * tcross.imag
e(rf'\draw[c{RED}, line width=0.9pt] ({f(cxx - 2.4)},{f(cyy - 2.4)}) -- ++(4.8,4.8) ({f(cxx - 2.4)},{f(cyy + 2.4)}) -- ++(4.8,-4.8);')
dot(cxc + Rc * a.real, cyc + Rc * a.imag)
text(cxc + Rc * a.real - 1.0, cyc + Rc * a.imag - 6.2, r'$W_t$')
fb_cx = xc + wc - BOX_W - 5.0
fbox(fb_cx, BOX_Y, BOX_W, BOX_H, 'purple')
cxcx = fb_cx + BOX_W / 2
text(cxcx, BOX_Y + BOX_H - 8.0, r'\textcolor{c5E4396}{\textbf{geodesic step} (BALM)}', 'note')
text(cxcx, BOX_Y + BOX_H - 19.5, r'$\|W_{t+1}\|_2<1$', 'fm')
text(cxcx, BOX_Y + BOX_H - 29.5, r'for every $\eta_t$', 'note')
text(cxcx, BOX_Y + 17.0, r'\textcolor{c5C616A}{\textbf{Euclidean step}}', 'note')
text(cxcx, BOX_Y + 6.8, r'\textcolor{c' + RED + r'}{of the same length leaves $\mathbb{B}$}', 'note')

# ---------------------------------------------------------------- legend
LGY = 6.8
LEGX = float(os.environ.get('LEGX', '47.7'))
items = [('blue', 'weight, moments'), ('orange', 'gradient'), ('green', 'square-root factors')]
prev = None
for k, (scheme, lab) in enumerate(items):
    dark, light, stroke, _ = COL[scheme]
    pos = f'({f(LEGX)},{f(LGY)})' if prev is None else f'([xshift=11pt]{prev}.east)'
    e(rf'\node[inner sep=0pt, minimum size=6.6pt, anchor=west, fill=c{light}, draw=c{stroke}, line width=0.45pt] (S{k}) at {pos} {{}};')
    e(rf'\fill[c{dark}] (S{k}.south west) rectangle (S{k}.center) (S{k}.center) rectangle (S{k}.north east);')
    e(rf'\draw[c{stroke}, line width=0.45pt] (S{k}.south west) rectangle (S{k}.north east);')
    e(rf'\node[leg, anchor=west] (L{k}) at ([xshift=2.6pt]S{k}.east) {{{lab}}};')
    prev = f'L{k}'
e(rf'\draw[gstep] ([xshift=11pt]{prev}.east) -- ++(14,0) coordinate (G);')
e(rf'\node[leg, anchor=west] (L8) at ([xshift=2.6pt]G) {{geodesic step (BALM)}};')
e(rf'\draw[c{COL["gray"][2]}, line width=0.7pt, dash pattern=on 2.0pt off 1.2pt, -{{Stealth[length=3.0pt,width=2.5pt]}}] ([xshift=11pt]L8.east) -- ++(14,0) coordinate (E);')
e(rf'\node[leg, anchor=west] (L9) at ([xshift=2.6pt]E) {{Euclidean step, parallel transport}};')
e(r'\end{tikzpicture}')

# ================================================================ document
colors = set()
for v in COL.values():
    colors.update(v)
colors.update([RED, '9DBDE6', '6E9DD6', '4680C4'])
head = r'''\RequirePackage{fix-cm}
\documentclass[border=0pt]{standalone}
\usepackage{amsmath,amssymb}
\usepackage[scaled=0.92]{helvet}
\usepackage{tikz}
\usetikzlibrary{arrows.meta}
''' + '\n'.join(rf'\definecolor{{c{c}}}{{HTML}}{{{c}}}' for c in sorted(colors)) + r'''
\DeclareFontShape{OT1}{cmr}{m}{n}{<->cmr10}{}
\DeclareFontShape{OML}{cmm}{m}{it}{<->cmmi10}{}
\DeclareFontShape{OMS}{cmsy}{m}{n}{<->cmsy10}{}
\DeclareFontShape{OMX}{cmex}{m}{n}{<->cmex10}{}
\DeclareFontShape{OT1}{cmr}{bx}{n}{<->cmbx10}{}
\DeclareMathOperator{\artanh}{artanh}
\tikzset{
  panel/.style={rounded corners=3pt, line width=0.7pt},
  fbox/.style={rounded corners=2pt, line width=0.5pt, fill=white},
  arr/.style={-{Stealth[length=4.0pt,width=3.4pt]}, line width=0.95pt, color=c2B5A97},
  gstep/.style={-{Stealth[length=3.6pt,width=3.0pt]}, line width=1.0pt, color=c5E4396},
  mom/.style={-{Stealth[length=3.4pt,width=2.8pt]}, line width=0.95pt},
  axis/.style={line width=0.55pt, color=black!70},
  ttl/.style={font=\sffamily\bfseries\fontsize{7.4}{8.6}\selectfont, anchor=base west},
  sub/.style={font=\sffamily\fontsize{6.0}{7.0}\selectfont, text=black!55},
  badge/.style={circle, inner sep=0pt, minimum size=8.8pt, text=white, font=\sffamily\bfseries\fontsize{6.2}{6.4}\selectfont},
  lab/.style={font=\fontsize{7.4}{8.4}\selectfont, inner sep=0.5pt},
  fm/.style={font=\fontsize{7.2}{8.2}\selectfont, inner sep=0.5pt},
  coef/.style={font=\fontsize{7.0}{8.0}\selectfont, inner sep=0pt},
  op/.style={font=\fontsize{8.0}{9.0}\selectfont, text=black!75},
  dim/.style={font=\fontsize{5.8}{6.6}\selectfont, text=black!55},
  dimsf/.style={font=\sffamily\fontsize{5.6}{6.4}\selectfont, text=cC0392B},
  tick/.style={font=\fontsize{6.2}{7.0}\selectfont, text=black!75, inner sep=0.5pt},
  note/.style={font=\sffamily\fontsize{6.0}{7.0}\selectfont, text=black!65},
  loop/.style={font=\sffamily\fontsize{6.4}{7.4}\selectfont, text=c5E4396, fill=white, inner xsep=3.5pt, inner ysep=1.2pt},
  leg/.style={font=\sffamily\fontsize{6.3}{7.3}\selectfont, text=black!78},
}
\thickmuskip=3.5mu plus 2mu\medmuskip=2.5mu plus 1mu\thinmuskip=2.2mu
\begin{document}
'''
doc = head + '\n'.join(OUT) + '\n\\end{document}\n'
OUTDIR = os.path.join(HERE, 'out')
os.makedirs(OUTDIR, exist_ok=True)
TEX = os.path.join(OUTDIR, 'fig_method.tex')
open(TEX, 'w').write(doc)
print(f'holonomy of the triangle: {math.degrees(hol):.1f} deg; |end of longest geodesic step| = {abs(ends[-1]):.4f}')
if '--no-compile' not in sys.argv:
    build = os.path.join(OUTDIR, 'fig_method_build')
    os.makedirs(build, exist_ok=True)
    r = subprocess.run(['pdflatex', '-interaction=nonstopmode', '-output-directory', build, TEX],
                       capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-3000:]); sys.exit(1)
    os.replace(os.path.join(build, 'fig_method.pdf'), os.path.join(OUTDIR, 'fig_method.pdf'))
    print('wrote figures/out/fig_method.pdf')

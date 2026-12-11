"""Figure 1 (overview of BALM): writes figures/out/fig_method.tex (TikZ) and compiles it to
figures/out/fig_method.pdf. Needs pdflatex with TikZ and the helvet package (any TeX Live or MacTeX).

Top row: one iteration (state, chart gradient, moments in the Moebius frame, geodesic step at the origin,
Moebius addition). Bottom row: (a) memory coordinates, (b) Moebius frame vs. parallel transport around a
geodesic triangle, (c) a geodesic step against a Euclidean step of the same length.
The disks are the exact two-dimensional slice {aI + bJ} of the matrix ball, a Poincare disk with metric
2|dw|^2/(1-|w|^2)^2 (curvature -2); geodesics are circular arcs orthogonal to the boundary, Moebius addition is
(a + z)/(1 + conj(a) z), and the rings are at equal geodesic distances from the center.

    python figures/fig_method.py                  # writes figures/out/fig_method.pdf
    python figures/fig_method.py --no-compile     # writes only the TikZ source
"""
import cmath, math, os, random, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = []
def e(s): OUT.append(s)
def f(x): return f'{x:.2f}'

# ---------------------------------------------------------------- colors (fill tile dark, tile light, stroke, bg)
COL = {
    'blue':   ('3E74B8', 'B3CDEC', '2C5C99', 'EEF3FA'),
    'orange': ('E58B3A', 'F7D2AE', 'B8651C', 'FDF3E8'),
    'green':  ('3D9A64', 'BCE2C8', '2A7A4C', 'ECF6EF'),
    'purple': ('8562BD', 'D6C8EE', '64479A', 'F3EFFA'),
    'gray':   ('8A8F98', 'D9DCE1', '5E636B', 'F5F6F8'),
}

def tile(x, y, rows, cols, cell, scheme, seed, density=0.42):
    """Matrix icon with bottom-left corner (x, y); returns its width and height."""
    dark, light, stroke, _ = COL[scheme]
    rng = random.Random(seed)
    w, h = cols * cell, rows * cell
    for i in range(rows):
        for j in range(cols):
            c = dark if rng.random() < density else light
            e(rf'\fill[fill=c{c}] ({f(x + j * cell)},{f(y + h - (i + 1) * cell)}) rectangle ++({f(cell)},{f(cell)});')
    for j in range(1, cols):
        e(rf'\draw[white, line width=0.35pt] ({f(x + j * cell)},{f(y)}) -- ++(0,{f(h)});')
    for i in range(1, rows):
        e(rf'\draw[white, line width=0.35pt] ({f(x)},{f(y + i * cell)}) -- ++({f(w)},0);')
    e(rf'\draw[c{stroke}, line width=0.45pt] ({f(x)},{f(y)}) rectangle ++({f(w)},{f(h)});')
    return w, h

def panel(x, y, w, h, scheme, title, sub=None, badge=None):
    _, _, stroke, bg = COL[scheme]
    e(rf'\draw[panel, draw=c{stroke}, fill=c{bg}] ({f(x)},{f(y)}) rectangle ++({f(w)},{f(h)});')
    tx = x + 5
    if badge is not None:
        e(rf'\node[badge, fill=c{stroke}] at ({f(x + 9)},{f(y + h - 8.2)}) {{{badge}}};')
        tx = x + 15.5
    e(rf'\node[ttl, text=c{stroke}] (T) at ({f(tx)},{f(y + h - 8.2)}) {{{title}}};')
    if sub:
        e(rf'\node[sub, anchor=base west] at ([xshift=2.2pt]T.base east) {{{sub}}};')

def fbox(x, y, w, h, scheme):
    _, _, stroke, _ = COL[scheme]
    e(rf'\draw[fbox, draw=c{stroke}!55] ({f(x)},{f(y)}) rectangle ++({f(w)},{f(h)});')

def text(x, y, s, style='lab', anchor='center', extra=''):
    e(rf'\node[{style}, anchor={anchor}{extra}] at ({f(x)},{f(y)}) {{{s}}};')

# ---------------------------------------------------------------- Poincare-disk helpers (unit disk coordinates)
def mobius_add(a, z):
    return (a + z) / (1 + a.conjugate() * z)

def geodesic_points(p, q, n=60):
    """Points of the geodesic from p to q: the image of the segment [0, phi_p(q)] under z -> p (+) z."""
    zq = (q - p) / (1 - p.conjugate() * q)
    return [mobius_add(p, zq * k / n) for k in range(n + 1)]

def ring_radii(d0=0.55, k=7):
    # metric 2|dw|^2/(1-|w|^2)^2: d(0, r) = sqrt(2) artanh r
    return [math.tanh(i * d0 / math.sqrt(2)) for i in range(1, k + 1)]

def disk(cx, cy, R, scheme='purple', rings=True, fill=True):
    _, light, stroke, bg = COL[scheme]
    if fill:
        e(rf'\shade[inner color=white, outer color=c{light}!70] ({f(cx)},{f(cy)}) circle ({f(R)});')
    if rings:
        for r in ring_radii():
            e(rf'\draw[c{stroke}!32, line width=0.3pt, dash pattern=on 0.9pt off 0.9pt] ({f(cx)},{f(cy)}) circle ({f(R * r)});')
    e(rf'\draw[c{stroke}, line width=0.9pt] ({f(cx)},{f(cy)}) circle ({f(R)});')

def path_pts(pts, cx, cy, R):
    return ' -- '.join(f'({f(cx + R * p.real)},{f(cy + R * p.imag)})' for p in pts)

def dot(x, y, color='black', r=1.15):
    e(rf'\fill[{color}] ({f(x)},{f(y)}) circle ({f(r)});')

# ================================================================ canvas
WIDTH, HEIGHT = 487.8, 214.0   # 6.75 in: the figure is placed at scale one
e(r'\begin{tikzpicture}[x=1pt, y=1pt]')
e(rf'\useasboundingbox (0,0) rectangle ({f(WIDTH)},{f(HEIGHT)});')

# ---------------------------------------------------------------- top row: one iteration
TY, TH = 112.0, 101.0          # bottom and height of the top-row panels
PW = [74.0, 109.0, 115.0, 80.0, 80.0]
GAP = (WIDTH - 2.0 - sum(PW)) / 4
PX = [1.0]
for w in PW[:-1]:
    PX.append(PX[-1] + w + GAP)
CELL = 3.3
ROWS = 7
TILE_Y = TY + 45.0             # bottom of the 7-row tiles
TILE_H = ROWS * CELL
LAB_Y = TILE_Y + TILE_H + 6.2  # labels above the tiles
DIM_Y = TILE_Y - 4.4           # shapes below the tiles
MID_Y = TILE_Y + TILE_H / 2
FB_Y, FB_H = TY + 5.0, 29.0    # formula boxes
F1_Y, F2_Y = FB_Y + 20.0, FB_Y + 8.6

# P0: the state
x0, w0 = PX[0], PW[0]
panel(x0, TY, w0, TH, 'blue', 'Contractive weight')
tx = x0 + 10.0
tw, th = tile(tx, TILE_Y, ROWS, 5, CELL, 'blue', 3)
text(tx + tw / 2, LAB_Y, r'$W_t$')
text(tx + tw / 2, DIM_Y, r'$m\times n$', 'dim')
sx = tx + tw + 9.0
for i, sv in enumerate([0.96, 0.85, 0.68, 0.49, 0.28]):
    e(rf'\fill[c{COL["blue"][0]}] ({f(sx + i * 5.6)},{f(TILE_Y)}) rectangle ++(3.9,{f(sv * th)});')
e(rf'\draw[c{COL["purple"][2]}, line width=0.55pt, dash pattern=on 1.6pt off 1.0pt] ({f(sx - 1.6)},{f(TILE_Y + th)}) -- ++(29.0,0);')
e(rf'\draw[black!45, line width=0.4pt] ({f(sx - 1.6)},{f(TILE_Y)}) -- ++(29.0,0);')
text(sx + 12.6, LAB_Y, r'$\sigma_i(W_t)<1$')
fbox(x0 + 4, FB_Y, w0 - 8, FB_H, 'blue')
text(x0 + w0 / 2, F1_Y, r'$P_t=I-W_tW_t^{\top}$', 'fm')
text(x0 + w0 / 2, F2_Y, r'$Q_t=I-W_t^{\top}W_t$', 'fm')

# P1: chart gradient
x1, w1 = PX[1], PW[1]
panel(x1, TY, w1, TH, 'orange', 'Chart gradient', badge=1)
spec1 = [(7, 7, 'green', 11, r'$P_t^{1/2}$', r'$m\times m$', r'$\times$'),
         (7, 5, 'orange', 12, r'$G_t$', r'$m\times n$', r'$\times$'),
         (5, 5, 'green', 13, r'$Q_t^{1/2}$', r'$n\times n$', r'$=$'),
         (7, 5, 'orange', 14, r'$\xi_t$', r'$m\times n$', None)]
OPW = 8.4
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
fbox(x1 + 4, FB_Y, w1 - 8, FB_H, 'orange')
text(x1 + w1 / 2, F1_Y, r'$G_t=\nabla_W\ell(W_t;\zeta_t)$', 'fm')
text(x1 + w1 / 2, F2_Y, r'$\xi_t=P_t^{1/2}\,G_t\,Q_t^{1/2}$', 'fm')

# P2: moments in the Moebius frame
x2, w2 = PX[2], PW[2]
panel(x2, TY, w2, TH, 'blue', 'Moments in the M\\"obius frame', badge=2)
parts = [('coef', r'$\beta_1$', 8.0), ('tile', ('blue', 21, r'$m_{t-1}$'), 5 * CELL), ('op', r'$+$', 9.5),
         ('coef', r'$(1{-}\beta_1)$', 19.0), ('tile', ('orange', 14, r'$\xi_t$'), 5 * CELL), ('op', r'$=$', 9.5),
         ('tile', ('blue', 23, r'$m_t$'), 5 * CELL), ('sp', None, 7.0), ('v', None, 6.0)]
total = sum(w for *_, w in parts)
xx = x2 + (w2 - total) / 2
for kind, val, w in parts:
    if kind == 'coef':
        text(xx + w / 2, MID_Y, val, 'coef')
    elif kind == 'op':
        text(xx + w / 2, MID_Y, val, 'op')
    elif kind == 'tile':
        scheme, seed, lab = val
        tile(xx, TILE_Y, ROWS, 5, CELL, scheme, seed)
        text(xx + w / 2, LAB_Y, lab)
        text(xx + w / 2, DIM_Y, r'$m\times n$', 'dim')
    elif kind == 'v':
        e(rf'\fill[c{COL["blue"][0]}] ({f(xx)},{f(MID_Y - 3.0)}) rectangle ++(6.0,6.0);')
        e(rf'\draw[c{COL["blue"][2]}, line width=0.45pt] ({f(xx)},{f(MID_Y - 3.0)}) rectangle ++(6.0,6.0);')
        text(xx + 3.0, LAB_Y, r'$v_t$')
        text(xx + 3.0, DIM_Y, r'$1\times1$', 'dim')
    xx += w
fbox(x2 + 4, FB_Y, w2 - 8, FB_H, 'blue')
text(x2 + w2 / 2, F1_Y, r'$v_t=\beta_2v_{t-1}+(1-\beta_2)\,\|\xi_t\|_F^2/N$', 'fm')
text(x2 + w2 / 2, F2_Y, r'$u_t=\hat m_t/(\sqrt{\hat v_t}+\epsilon)$', 'fm')

# P3: geodesic step at the origin
x3, w3 = PX[3], PW[3]
panel(x3, TY, w3, TH, 'purple', 'Geodesic step', badge=3)
R3 = 21.0
cx3, cy3 = x3 + w3 / 2, MID_Y + 2.5
disk(cx3, cy3, R3)
z3 = cmath.rect(0.80, math.radians(30))
e(rf'\draw[gstep] ({f(cx3)},{f(cy3)}) -- ({f(cx3 + R3 * z3.real)},{f(cy3 + R3 * z3.imag)});')
dot(cx3, cy3); text(cx3 - 1.0, cy3 - 4.6, r'$0$', 'lab')
dot(cx3 + R3 * z3.real, cy3 + R3 * z3.imag, f'c{COL["purple"][2]}')
text(cx3 + R3 * z3.real + 2.5, cy3 + R3 * z3.imag - 6.2, r'$Z_t$', 'lab')
fbox(x3 + 4, FB_Y, w3 - 8, FB_H, 'purple')
text(x3 + w3 / 2, F1_Y, r'$Z_t=\mathrm{Exp}_0(-\eta_tu_t)$', 'fm')
text(x3 + w3 / 2, F2_Y, r'$=-U\tanh(\eta_t\Sigma)V^{\top}$', 'fm')

# P4: Moebius addition
x4, w4 = PX[4], PW[4]
panel(x4, TY, w4, TH, 'purple', 'M\\"obius addition', badge=4)
R4 = 21.0
cx4, cy4 = x4 + w4 / 2, cy3
disk(cx4, cy4, R4)
a4 = cmath.rect(0.50, math.radians(240))
q4 = mobius_add(a4, z3)
e(rf'\draw[gstep] {path_pts(geodesic_points(a4, q4), cx4, cy4, R4)};')
dot(cx4 + R4 * a4.real, cy4 + R4 * a4.imag)
dot(cx4 + R4 * q4.real, cy4 + R4 * q4.imag, f'c{COL["purple"][2]}')
text(cx4 + R4 * a4.real + 1.0, cy4 + R4 * a4.imag - 5.8, r'$W_t$', 'lab')
text(cx4 + R4 * q4.real - 1.0, cy4 + R4 * q4.imag - 6.4, r'$W_{t+1}$', 'lab')
fbox(x4 + 4, FB_Y, w4 - 8, FB_H, 'purple')
text(x4 + w4 / 2, F1_Y, r'$W_{t+1}=W_t\oplus Z_t$', 'fm')
text(x4 + w4 / 2, F2_Y, r'$d(W_t,W_{t+1})=\eta_t\|u_t\|_F$', 'fm')

# arrows between the top panels
for k in range(4):
    e(rf'\draw[arr] ({f(PX[k] + PW[k] + 0.4)},{f(MID_Y)}) -- ({f(PX[k + 1] - 0.4)},{f(MID_Y)});')

# next-iteration loop in the gap between the rows
LY = 104.4
c_loop = 'c' + COL['purple'][2]
e(rf'\draw[{c_loop}, line width=0.7pt, -{{Stealth[length=3.4pt,width=2.8pt]}}, rounded corners=3pt] '
  rf'({f(PX[4] + PW[4] / 2)},{f(TY)}) -- ({f(PX[4] + PW[4] / 2)},{f(LY)}) -- ({f(PX[0] + PW[0] / 2)},{f(LY)}) -- ({f(PX[0] + PW[0] / 2)},{f(TY)});')
e(rf'\node[loop] at ({f((PX[0] + PX[4] + PW[4]) / 2)},{f(LY)}) {{next iteration:\ \ $(W_t,\,m_{{t-1}},\,v_{{t-1}})\leftarrow(W_{{t+1}},\,m_t,\,v_t)$}};')

# ---------------------------------------------------------------- bottom row: the geometry
BY, BH = 15.5, 82.0
BW = [170.0, 150.0, 150.0]
BGAP = (WIDTH - 2.0 - sum(BW)) / 2
BX = [1.0, 1.0 + BW[0] + BGAP, 1.0 + BW[0] + BW[1] + 2 * BGAP]

# (a) memory coordinates: sigma ruler -> mu ruler
xa, wa = BX[0], BW[0]
panel(xa, BY, wa, BH, 'blue', '(a) Memory coordinates', sub="Fisher's $z$ of the singular values")
rx0, rx1 = xa + 16.0, xa + 97.0
ys, ym = BY + 52.0, BY + 21.0
MU_MAX = 4.25
def X_s(sv): return rx0 + (rx1 - rx0) * sv
def X_m(mv): return rx0 + (rx1 - rx0) * mv / MU_MAX
taus = [2, 10, 100, 1000]
shades = ['B3CDEC', '7FA9DB', '4F85C6', '2C5C99']
for t, c in zip(taus, shades):
    sv = 1 - 1 / t; mv = math.atanh(sv)
    e(rf'\draw[c{c}, line width=0.75pt] ({f(X_s(sv))},{f(ys)}) -- ({f(X_m(mv))},{f(ym)});')
e(rf'\draw[axis] ({f(rx0)},{f(ys)}) -- ({f(rx1)},{f(ys)});')
e(rf'\draw[c{COL["purple"][2]}, line width=1.1pt] ({f(rx1)},{f(ys - 3.0)}) -- ({f(rx1)},{f(ys + 3.0)});')
e(rf'\draw[axis, -{{Stealth[length=2.8pt,width=2.4pt]}}] ({f(rx0)},{f(ym)}) -- ({f(rx1 + 6)},{f(ym)});')
for t, c in zip(taus, shades):
    sv = 1 - 1 / t; mv = math.atanh(sv)
    e(rf'\fill[c{c}] ({f(X_s(sv))},{f(ys)}) circle (1.3);')
    e(rf'\fill[c{c}] ({f(X_m(mv))},{f(ym)}) circle (1.3);')
    lab = {2: r'$\tau=2$', 10: r'$10$', 100: r'$10^2$', 1000: r'$10^3$'}[t]
    text(X_m(mv), ym - 6.0, lab, 'tick')
text(rx0 - 9.0, ys, r'$\sigma$', 'lab')
text(rx0 - 9.0, ym, r'$\mu$', 'lab')
text(rx0, ys + 5.6, r'$0$', 'tick')
text(rx0, ym + 5.0, r'$0$', 'tick')
text(rx1, ys + 6.2, r'$1$', 'tick')
text(rx1 + 6.0, ym + 5.0, r'$\infty$', 'tick')
fbox(xa + wa - 63.0, BY + 6.0, 58.0, 52.0, 'blue')
fx = xa + wa - 34.0
text(fx, BY + 47.5, r'$\mu_i=\operatorname{artanh}\sigma_i$', 'fm')
text(fx, BY + 35.0, r'$\phantom{\mu_i}=\tfrac12\log(2\tau_i-1)$', 'fm')
text(fx, BY + 20.5, r'$d(0,W)=\|\mu(W)\|_2$', 'fm')
text(fx, BY + 10.5, r'boundary at $\mu=\infty$', 'note')

# (b) Moebius frame vs. parallel transport
xb, wb = BX[1], BW[1]
panel(xb, BY, wb, BH, 'blue', '(b) M\\"obius frame', sub=r'vs.\ parallel transport')
Rb = 27.0
cxb, cyb = xb + 35.0, BY + 37.0
disk(cxb, cyb, Rb, 'blue', rings=False)
A = complex(-0.46, -0.30); B = complex(0.50, -0.30); C = complex(0.02, 0.56)
for p, q in [(A, B), (B, C), (C, A)]:
    e(rf'\draw[c{COL["gray"][2]}, line width=0.6pt] {path_pts(geodesic_points(p, q), cxb, cyb, Rb)};')
def tangent(p, q):
    pts = geodesic_points(p, q, 400)
    d = pts[1] - pts[0]
    return d / abs(d)
def angle_at(p, q, r):
    return abs(cmath.phase(tangent(p, r) / tangent(p, q)))
alpha, beta, gamma = angle_at(A, B, C), angle_at(B, C, A), angle_at(C, A, B)
hol = math.pi - (alpha + beta + gamma)
for p, lab, dx, dy in [(A, r'$A$', -5.2, -2.6), (B, r'$B$', 5.0, -3.0), (C, r'$C$', 0.0, 5.2)]:
    dot(cxb + Rb * p.real, cyb + Rb * p.imag, f'c{COL["gray"][2]}', 1.0)
    text(cxb + Rb * p.real + dx, cyb + Rb * p.imag + dy, lab, 'lab')
v0 = cmath.rect(1.0, math.radians(102))
vT = v0 * cmath.rect(1.0, -hol)
L = 14.5
ax, ay = cxb + Rb * A.real, cyb + Rb * A.imag
e(rf'\draw[mom, c{COL["gray"][0]}, dash pattern=on 1.8pt off 1.1pt] ({f(ax)},{f(ay)}) -- ++({f(L * vT.real)},{f(L * vT.imag)});')
e(rf'\draw[mom, c{COL["blue"][2]}] ({f(ax)},{f(ay)}) -- ++({f(L * v0.real)},{f(L * v0.imag)});')
a0, a1 = math.degrees(cmath.phase(vT)), math.degrees(cmath.phase(v0))
e(rf'\draw[c{COL["gray"][2]}, line width=0.45pt] ([shift=({f(a0)}:8.0)]{f(ax)},{f(ay)}) arc ({f(a0)}:{f(a1)}:8.0);')
fbox(xb + 68.0, BY + 6.0, wb - 73.0, 52.0, 'blue')
fxb = xb + 68.0 + (wb - 73.0) / 2
text(fxb, BY + 48.5, r'\textcolor{c2C5C99}{frame (\textbf{BALM})}', 'note')
text(fxb, BY + 39.0, r'$\Theta_{B\to C}\circ\Theta_{A\to B}=\Theta_{A\to C}$', 'fm')
text(fxb, BY + 23.5, r'\textcolor{c5E636B}{parallel transport}', 'note')
text(fxb, BY + 14.0, r'$\Pi_{B\to C}\circ\Pi_{A\to B}\neq\Pi_{A\to C}$', 'fm')

# (c) geodesic vs. Euclidean step
xc, wc = BX[2], BW[2]
panel(xc, BY, wc, BH, 'purple', '(c) Any step size is stable')
Rc = 27.0
cxc, cyc = xc + 35.0, BY + 37.0
disk(cxc, cyc, Rc)
a = cmath.rect(0.50, math.radians(230))
direction = cmath.rect(1.0, math.radians(20))
h = 2.8                                    # chart length of both steps
zc = math.tanh(h / math.sqrt(2)) * direction
qc = mobius_add(a, zc)
# a Euclidean step in the same direction: it leaves the disk where |a + t d| = 1
bq = (a.conjugate() * direction).real
t_exit = -bq + math.sqrt(bq * bq - (abs(a) ** 2 - 1))
tcross = a + t_exit * direction
eu = a + (t_exit + 0.16) * direction
e(rf'\draw[c{COL["gray"][2]}, line width=0.65pt, dash pattern=on 2.0pt off 1.2pt, -{{Stealth[length=3.0pt,width=2.4pt]}}] '
  rf'({f(cxc + Rc * a.real)},{f(cyc + Rc * a.imag)}) -- ({f(cxc + Rc * eu.real)},{f(cyc + Rc * eu.imag)});')
e(rf'\draw[gstep] {path_pts(geodesic_points(a, qc), cxc, cyc, Rc)};')
cxx, cyy = cxc + Rc * tcross.real, cyc + Rc * tcross.imag
e(rf'\draw[cC0392B, line width=0.85pt] ({f(cxx - 2.3)},{f(cyy - 2.3)}) -- ++(4.6,4.6) ({f(cxx - 2.3)},{f(cyy + 2.3)}) -- ++(4.6,-4.6);')
dot(cxc + Rc * a.real, cyc + Rc * a.imag)
dot(cxc + Rc * qc.real, cyc + Rc * qc.imag, f'c{COL["purple"][2]}')
text(cxc + Rc * a.real - 2.0, cyc + Rc * a.imag - 5.6, r'$W_t$', 'lab')
fbox(xc + 68.0, BY + 6.0, wc - 73.0, 52.0, 'purple')
fxc = xc + 68.0 + (wc - 73.0) / 2
text(fxc, BY + 48.5, r'\textcolor{c64479A}{geodesic step (\textbf{BALM})}', 'note')
text(fxc, BY + 39.0, r'$\|W_{t+1}\|_2<1$', 'fm')
text(fxc, BY + 23.5, r'\textcolor{c5E636B}{Euclidean step, same length}', 'note')
text(fxc, BY + 14.0, r'can leave $\mathbb{B}$', 'fm')

# ---------------------------------------------------------------- legend (items placed one after the other)
LGY = 6.6
items = [('blue', 'weight, first moment'), ('orange', 'gradient'), ('green', 'square-root factors'),
         ('purple', 'geodesic step')]
prev = None
for k, (scheme, lab) in enumerate(items):
    dark, light, stroke, _ = COL[scheme]
    pos = f'(88.0,{f(LGY)})' if prev is None else f'([xshift=11pt]{prev}.east)'
    e(rf'\node[inner sep=0pt, minimum size=6.4pt, anchor=west, fill=c{light}, draw=c{stroke}, line width=0.4pt] (S{k}) at {pos} {{}};')
    e(rf'\fill[c{dark}] (S{k}.south west) rectangle (S{k}.center) (S{k}.center) rectangle (S{k}.north east);')
    e(rf'\draw[c{stroke}, line width=0.4pt] (S{k}.south west) rectangle (S{k}.north east);')
    e(rf'\node[leg, anchor=west] (L{k}) at ([xshift=2.2pt]S{k}.east) {{{lab}}};')
    prev = f'L{k}'
e(rf'\draw[c{COL["gray"][2]}, line width=0.65pt, dash pattern=on 2.0pt off 1.2pt, -{{Stealth[length=3.0pt,width=2.4pt]}}] ([xshift=11pt]{prev}.east) -- ++(13,0) coordinate (E);')
e(rf'\node[leg, anchor=west] at ([xshift=2.2pt]E) {{Euclidean step, transport}};')
e(r'\end{tikzpicture}')

# ================================================================ document
colors = set()
for v in COL.values():
    colors.update(v)
colors.update(['C0392B', '2C5C99', '5E636B', '64479A', 'B3CDEC', '7FA9DB', '4F85C6'])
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
  panel/.style={rounded corners=2.6pt, line width=0.6pt},
  fbox/.style={rounded corners=1.8pt, line width=0.45pt, fill=white},
  arr/.style={-{Stealth[length=3.6pt,width=3.0pt]}, line width=0.8pt, color=c2C5C99},
  gstep/.style={-{Stealth[length=3.4pt,width=2.8pt]}, line width=0.9pt, color=c64479A},
  mom/.style={-{Stealth[length=3.2pt,width=2.6pt]}, line width=0.85pt},
  axis/.style={line width=0.55pt, color=black!70},
  ttl/.style={font=\sffamily\bfseries\fontsize{6.9}{8.2}\selectfont, anchor=base west, yshift=-2.4pt},
  sub/.style={font=\sffamily\fontsize{5.6}{6.6}\selectfont, text=black!55},
  badge/.style={circle, inner sep=0pt, minimum size=8.2pt, text=white, font=\sffamily\bfseries\fontsize{5.8}{6}\selectfont},
  lab/.style={font=\fontsize{6.9}{8}\selectfont, inner sep=0.5pt},
  fm/.style={font=\fontsize{6.6}{7.6}\selectfont, inner sep=0.5pt},
  coef/.style={font=\fontsize{6.4}{7.4}\selectfont, inner sep=0pt},
  op/.style={font=\fontsize{7.4}{8.4}\selectfont, text=black!75},
  dim/.style={font=\fontsize{5.3}{6.2}\selectfont, text=black!55},
  tick/.style={font=\fontsize{5.8}{6.8}\selectfont, text=black!75},
  note/.style={font=\sffamily\fontsize{5.5}{6.5}\selectfont, text=black!60},
  loop/.style={font=\sffamily\fontsize{6.0}{7}\selectfont, text=c64479A, fill=white, inner xsep=3pt, inner ysep=1.0pt},
  leg/.style={font=\sffamily\fontsize{5.8}{6.8}\selectfont, text=black!75},
}
\thickmuskip=3.5mu plus 2mu\medmuskip=2.5mu plus 1mu\thinmuskip=2.2mu
\begin{document}
'''
doc = head + '\n'.join(OUT) + '\n\\end{document}\n'
OUTDIR = os.path.join(HERE, 'out')
os.makedirs(OUTDIR, exist_ok=True)
TEX = os.path.join(OUTDIR, 'fig_method.tex')
open(TEX, 'w').write(doc)
print(f'holonomy of the triangle: {math.degrees(hol):.1f} deg; geodesic end |W_t+1| = {abs(qc):.3f}')
if '--no-compile' not in sys.argv:
    build = os.path.join(OUTDIR, 'fig_method_build')
    os.makedirs(build, exist_ok=True)
    r = subprocess.run(['pdflatex', '-interaction=nonstopmode', '-output-directory', build, TEX],
                       capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-3000:]); sys.exit(1)
    os.replace(os.path.join(build, 'fig_method.pdf'), os.path.join(OUTDIR, 'fig_method.pdf'))
    print('wrote figures/out/fig_method.pdf')

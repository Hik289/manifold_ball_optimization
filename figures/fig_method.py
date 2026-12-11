"""Figure 1 (overview of BALM): writes figures/out/fig_method.tex (TikZ) and compiles it to
figures/out/fig_method.pdf. Needs pdflatex with TikZ and the helvet package (any TeX Live or MacTeX).

Four disks, each the exact two-dimensional slice {aI + bJ} of the strict contractions: a Poincare disk with metric
2|dw|^2/(1-|w|^2)^2 (curvature -2), in which geodesics are circular arcs orthogonal to the boundary, Moebius
addition is (a + z)/(1 + conj(a) z), and the dotted rings lie at equal geodesic distances from the center.
(a) disks of equal geodesic radius along a diameter, each spanning the same range of mu = artanh(sigma);
(b) one step of BALM: the step Z_t at the origin and its image W_t (+) Z_t, a geodesic of the same length;
(c) the Moebius frame against parallel transport around a geodesic triangle (exact holonomy);
(d) geodesic steps of growing length against a Euclidean step.

    python figures/fig_method.py                  # writes figures/out/fig_method.pdf
    python figures/fig_method.py --no-compile     # writes only the TikZ source
"""
import cmath, math, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = []
def e(s): OUT.append(s)
def f(x): return f'{x:.2f}'

# ---------------------------------------------------------------- palette: (dark, light, stroke)
COL = {
    'blue':   ('3F76BA', 'BBD2EE', '2B5A97'),
    'orange': ('E4893B', 'F8D6B6', 'B5621B'),
    'purple': ('8463BC', 'DACEF0', '5E4396'),
    'gray':   ('8A8F98', 'DCDFE4', '5C616A'),
}
RED = 'C0392B'
PANEL_BG, PANEL_LINE = 'F7F8FC', 'DFE3EC'

def text(x, y, s, style='lab', anchor='center', extra=''):
    e(rf'\node[{style}, anchor={anchor}{extra}] at ({f(x)},{f(y)}) {{{s}}};')

def dot(x, y, color='black', r=1.3):
    e(rf'\fill[{color}] ({f(x)},{f(y)}) circle ({f(r)});')

# ---------------------------------------------------------------- Poincare-disk helpers (unit-disk coordinates)
SQ2 = math.sqrt(2.0)
DELTA = math.log(3.0) / 4.0          # half the ring spacing, in units of artanh|w|

def mobius_add(a, z):
    return (a + z) / (1 + a.conjugate() * z)

def geodesic_points(p, q, n=80):
    """The geodesic from p to q: the image of the segment [0, phi_p(q)] under z -> p (+) z."""
    zq = (q - p) / (1 - p.conjugate() * q)
    return [mobius_add(p, zq * k / n) for k in range(n + 1)]

def tangent(p, q):
    pts = geodesic_points(p, q, 600)
    d = pts[1] - pts[0]
    return d / abs(d)

def ring_radii(k=7):
    # rings at artanh|w| = (2i+1) DELTA, i.e. at equal geodesic distances sqrt(2) * 2 DELTA
    return [math.tanh((2 * i + 1) * DELTA) for i in range(k)]

class Disk:
    def __init__(self, cx, cy, R):
        self.cx, self.cy, self.R = cx, cy, R
    def xy(self, w):
        return self.cx + self.R * w.real, self.cy + self.R * w.imag
    def pt(self, w):
        x, y = self.xy(w)
        return f'({f(x)},{f(y)})'
    def path(self, pts):
        return ' -- '.join(self.pt(p) for p in pts)
    def draw(self, rings=True):
        _, light, stroke = COL['purple']
        e(rf'\shade[inner color=white, outer color=c{light}!85] ({f(self.cx)},{f(self.cy)}) circle ({f(self.R)});')
        if rings:
            for r in ring_radii():
                e(rf'\draw[c{stroke}!28, line width=0.3pt, dash pattern=on 0.9pt off 0.9pt] '
                  rf'({f(self.cx)},{f(self.cy)}) circle ({f(self.R * r)});')
    def rim(self):
        e(rf'\draw[c{COL["purple"][2]}, line width=1.0pt] ({f(self.cx)},{f(self.cy)}) circle ({f(self.R)});')

# ================================================================ canvas
WIDTH = 487.8
NP, GAP = 4, 7.0
PW = (WIDTH - 1.6 - (NP - 1) * GAP) / NP
PY, PH = 0.8, 135.0
HEIGHT = PY + PH + 0.8
R = 45.0
CY = PY + 31.0 + R                    # disk centers; two key lines below the disks
TITLE_Y = PY + PH - 10.6
K1_Y, K2_Y = PY + 19.4, PY + 8.6       # key lines
PX = [0.8 + k * (PW + GAP) for k in range(NP)]

e(r'\begin{tikzpicture}[x=1pt, y=1pt]')
e(rf'\useasboundingbox (0,0) rectangle ({f(WIDTH)},{f(HEIGHT)});')

TITLES = ['Memory is distance', 'One step of BALM', 'Path-independent momentum', 'Stable for every step size']
for k in range(NP):
    e(rf'\draw[panel] ({f(PX[k])},{f(PY)}) rectangle ++({f(PW)},{f(PH)});')
    e(rf'\node[ttl] at ({f(PX[k] + PW / 2)},{f(TITLE_Y)}) {{({"abcd"[k]})\ \ {TITLES[k]}}};')

def key(x, y, sample, label):
    """One key line: a line sample (or none) followed by its label, starting at x (centered at x without sample)."""
    if sample is None:
        text(x, y, label, 'key')
        return
    e(rf'\node[key, anchor=west] (K) at ({f(x)},{f(y)}) {{{label}}};')
    e(rf'\path (K.west) ++(-3.0,0) coordinate (KE);')
    e(rf'\draw[{sample}] ([xshift=-12pt]KE) -- (KE);')

def key_pair(xc, y, sample, label, width):
    """A key line with its sample, centered as a whole at xc (width: estimated text width in pt)."""
    x0 = xc - (width + 15.0) / 2 + 15.0
    key(x0, y, sample, label)

# ---------------------------------------------------------------- (a) memory is distance
D = Disk(PX[0] + PW / 2, CY, R)
D.draw()
_, blight, bstroke = COL['blue']
beads = []
for k in range(-6, 7):
    lo, hi = math.tanh((2 * abs(k) - 1) * DELTA), math.tanh((2 * abs(k) + 1) * DELTA)
    if k == 0:
        lo, hi = -hi, hi
    c, r = (lo + hi) / 2, (hi - lo) / 2           # Euclidean circle with this diameter on the real axis
    if k < 0:
        c = -c
    beads.append((k, c, r))
for k, c, r in beads:
    if r * R < 0.18:
        continue
    shade = 'c' + (COL['blue'][1] if k % 2 == 0 else 'DCE8F7')
    e(rf'\filldraw[fill={shade}, draw=c{bstroke}, line width={0.55 if r * R > 2 else 0.35}pt] '
      rf'({f(D.cx + R * c)},{f(D.cy)}) circle ({f(R * r)});')
D.rim()
key(D.cx, K1_Y, None, r'$\mu_i=\operatorname{artanh}\sigma_i=\tfrac12\log(2\tau_i-1)$')
key(D.cx, K2_Y, None, r'the rim $\|W\|_2=1$ is infinitely far')

# ---------------------------------------------------------------- (b) one step of BALM
D = Disk(PX[1] + PW / 2, CY, R)
D.draw()
a = complex(-0.50, -0.06)                       # W_t
z = cmath.rect(0.56, math.radians(96))          # Z_t = Exp_0(-eta u_t)
q = mobius_add(a, z)                            # W_{t+1}
pc = COL['purple'][2]
xi = cmath.rect(0.36, math.radians(96 + 180 + 22))   # chart gradient at the origin
oc = COL['orange'][2]
e(rf'\draw[mom, c{oc}] {D.pt(0j)} -- {D.pt(xi)};')
text(*D.xy(xi + complex(0.12, -0.02)), r'\textcolor{c' + oc + r'}{$\xi_t$}', 'lab')
e(rf'\draw[gstep, c{pc}!45] {D.pt(0j)} -- {D.pt(z)};')
e(rf'\draw[gstep] {D.path(geodesic_points(a, q))};')
e(rf'\draw[mapar] {D.pt(complex(-0.045, 0.0))} -- {D.pt(a + complex(0.055, 0.0))};')
text(*D.xy(complex(-0.235, -0.145)), r'$W_t\oplus\cdot$', 'small')
dot(*D.xy(0j))
text(*D.xy(complex(0.11, 0.07)), r'$0$', 'lab')
dot(*D.xy(a))
text(*D.xy(a + complex(-0.165, -0.035)), r'$W_t$', 'lab')
dot(*D.xy(z), f'c{pc}!55')
text(*D.xy(z + complex(0.16, 0.0)), r'$Z_t$', 'lab')
dot(*D.xy(q), f'c{pc}')
text(*D.xy(q + complex(0.215, 0.075)), r'$W_{t+1}$', 'lab')
D.rim()
key(D.cx, K1_Y, None, r'$\xi_t$ and $Z_t=\mathrm{Exp}_0(-\eta_tu_t)$ at $0$')
key(D.cx, K2_Y, None, r'$W_{t+1}=W_t\oplus Z_t$')

# ---------------------------------------------------------------- (c) Moebius frame vs. parallel transport
D = Disk(PX[2] + PW / 2, CY, R)
D.draw(rings=False)
A = complex(-0.50, -0.30); B = complex(0.52, -0.32); C = complex(0.04, 0.56)
gc = COL['gray'][2]
for p, s in [(A, B), (B, C), (C, A)]:
    e(rf'\draw[c{gc}, line width=0.7pt] {D.path(geodesic_points(p, s))};')
def angle_at(p, q_, r_):
    return abs(cmath.phase(tangent(p, r_) / tangent(p, q_)))
alpha, beta, gamma = angle_at(A, B, C), angle_at(B, C, A), angle_at(C, A, B)
hol = math.pi - (alpha + beta + gamma)          # rotation of parallel transport around the loop
for p, s in [(A, B), (B, C), (C, A)]:
    g = geodesic_points(p, s, 80)
    e(rf'\draw[c{gc}, line width=0.7pt, -{{Stealth[length=2.6pt,width=2.4pt]}}] {D.pt(g[38])} -- {D.pt(g[44])};')
for p, lab, d in [(A, r'$W$', complex(-0.15, -0.10)), (B, r"$W'$", complex(0.17, -0.10)), (C, r"$W''$", complex(0.02, 0.15))]:
    dot(*D.xy(p), f'c{gc}', 1.15)
    text(*D.xy(p + d), lab)
tAB, tAC = tangent(A, B), tangent(A, C)
bis = (tAB + tAC) / abs(tAB + tAC)              # bisector of the corner at W
vT = bis                                        # momentum after the loop under parallel transport
v0 = vT * cmath.rect(1.0, hol)                  # momentum kept by the Moebius frame
L = 16.5
ax, ay = D.xy(A)
e(rf'\draw[mom, c{COL["gray"][0]}, dash pattern=on 1.9pt off 1.1pt] ({f(ax)},{f(ay)}) -- ++({f(L * vT.real)},{f(L * vT.imag)});')
e(rf'\draw[mom, c{COL["blue"][2]}] ({f(ax)},{f(ay)}) -- ++({f(L * v0.real)},{f(L * v0.imag)});')
a0, a1 = math.degrees(cmath.phase(vT)), math.degrees(cmath.phase(v0))
e(rf'\draw[c{RED}, line width=0.6pt] ([shift=({f(a0)}:9.5)]{f(ax)},{f(ay)}) arc ({f(a0)}:{f(a1)}:9.5);')
D.rim()
key_pair(D.cx, K1_Y, f'mom, c{COL["blue"][2]}', r'\textcolor{c2B5A97}{M\"obius frame: unchanged}', 66.0)
key_pair(D.cx, K2_Y, f'mom, c{COL["gray"][0]}, dash pattern=on 1.9pt off 1.1pt',
         r'transport: turned by \textcolor{c' + RED + r'}{holonomy}', 78.0)

# ---------------------------------------------------------------- (d) stable for every step size
D = Disk(PX[3] + PW / 2, CY, R)
D.draw()
a = cmath.rect(0.52, math.radians(228))
direction = cmath.rect(1.0, math.radians(24))
lengths = [0.5, 1.0, 2.0, 3.0]                  # Frobenius lengths of the steps in the chart
ends = [mobius_add(a, math.tanh(h / SQ2) * direction) for h in lengths]
bq = (a.conjugate() * direction).real           # the Euclidean step leaves where |a + t d| = 1
t_exit = -bq + math.sqrt(bq * bq - (abs(a) ** 2 - 1))
tcross = a + t_exit * direction
eu = a + (t_exit + 0.20) * direction
e(rf'\draw[c{COL["gray"][2]}, line width=0.7pt, dash pattern=on 2.0pt off 1.2pt, -{{Stealth[length=3.0pt,width=2.5pt]}}] '
  rf'{D.pt(a)} -- {D.pt(eu)};')
e(rf'\draw[gstep] {D.path(geodesic_points(a, ends[-1]))};')
for qq in ends[:-1]:
    e(rf'\filldraw[fill=white, draw=c{pc}, line width=0.6pt] {D.pt(qq)} circle (1.5);')
D.rim()
xx, yy = D.xy(tcross)
e(rf'\draw[c{RED}, line width=0.9pt] ({f(xx - 2.5)},{f(yy - 2.5)}) -- ++(5.0,5.0) ({f(xx - 2.5)},{f(yy + 2.5)}) -- ++(5.0,-5.0);')
dot(*D.xy(a))
text(*D.xy(a + complex(-0.02, -0.15)), r'$W_t$')
key_pair(D.cx, K1_Y, 'gstep', r'\textcolor{c5E4396}{geodesic steps stay inside}', 74.0)
key_pair(D.cx, K2_Y, f'c{COL["gray"][2]}, line width=0.7pt, dash pattern=on 2.0pt off 1.2pt, -{{Stealth[length=3.0pt,width=2.5pt]}}',
         r'Euclidean step leaves', 56.0)
e(r'\end{tikzpicture}')

# ================================================================ document
colors = set()
for v in COL.values():
    colors.update(v)
colors.update([RED, PANEL_BG, PANEL_LINE, 'DCE8F7'])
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
\tikzset{
  panel/.style={rounded corners=3.5pt, line width=0.6pt, draw=c''' + PANEL_LINE + r''', fill=c''' + PANEL_BG + r'''},
  gstep/.style={-{Stealth[length=3.6pt,width=3.0pt]}, line width=1.05pt, color=c5E4396},
  mapar/.style={-{Stealth[length=3.0pt,width=2.6pt]}, line width=0.6pt, color=c5C616A, dash pattern=on 1.6pt off 1.1pt},
  mom/.style={-{Stealth[length=3.4pt,width=2.8pt]}, line width=0.95pt},
  ttl/.style={font=\sffamily\bfseries\fontsize{7.5}{8.7}\selectfont, text=black!82},
  lab/.style={font=\fontsize{7.4}{8.4}\selectfont, inner sep=0.5pt},
  small/.style={font=\fontsize{6.6}{7.6}\selectfont, inner sep=0.5pt, text=c5C616A},
  rimlab/.style={font=\fontsize{6.4}{7.4}\selectfont, inner sep=0.8pt, text=c5E4396},
  key/.style={font=\sffamily\fontsize{6.3}{7.3}\selectfont, text=black!72, inner sep=0.5pt},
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

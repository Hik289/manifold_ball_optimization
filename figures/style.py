"""Shared plotting style for all data figures (Times/STIX, exact print widths)."""
import matplotlib as mpl
import matplotlib.pyplot as plt

COL = 3.25      # ICML column width (in)
FULL = 6.75     # ICML text width (in)

NAME = {
    'ours': r'M\"obiusAdam (ours)',
    'proj': 'Projected Adam',
    'sn': 'Spectral normalization',
    'chart': 'Fixed exponential chart',
    'adam': 'Unconstrained Adam',
    'orth': 'Orthogonal (expRNN)',
    'ignn': r'IGNN $\ell_\infty$ projection',
    'ours_T': 'with parallel transport',
    'ours_elem': 'entrywise second moment',
}
MPL_NAME = {k: v.replace(r'M\"obius', 'Möbius') for k, v in NAME.items()}
COLOR = {
    'ours': '#0b8a3c', 'proj': '#7a7a7a', 'sn': '#e09f3e', 'chart': '#2f6fd0',
    'adam': '#8e5ab5', 'orth': '#9c6b4e', 'ignn': '#c0392b', 'ours_T': '#7fc99a', 'ours_elem': '#b9e2c6',
}
ORDER = ['proj', 'sn', 'chart', 'adam', 'orth', 'ignn', 'ours_elem', 'ours_T', 'ours']


def setup():
    mpl.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'STIXGeneral', 'DejaVu Serif'],
        'mathtext.fontset': 'stix',
        'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8.5,
        'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
        'axes.linewidth': 0.6, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
        'xtick.minor.width': 0.4, 'ytick.minor.width': 0.4,
        'axes.spines.top': False, 'axes.spines.right': False,
        'lines.linewidth': 1.2, 'legend.frameon': False,
        'savefig.bbox': 'tight', 'savefig.pad_inches': 0.01, 'pdf.fonttype': 42,
        'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.5,
    })


def panel_label(ax, s):
    ax.set_title(s, loc='left', fontweight='bold', pad=3)

"""Where the figure and table scripts read results and write their output.

RESULTS  raw results (default: <repo>/results, the runs of the paper; MBOPT_RESULTS=runs uses your own runs)
OUT      figures (PDF and PNG) in figures/out, LaTeX table rows in figures/out/tables
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS = os.path.abspath(os.path.join(ROOT, os.environ.get('MBOPT_RESULTS', 'results')))
OUT = os.path.join(HERE, 'out')
TABLES = os.path.join(OUT, 'tables')
os.makedirs(TABLES, exist_ok=True)


def results_path(*parts):
    """A path inside the results folder."""
    return os.path.join(RESULTS, *parts)


def output_path(*parts):
    """A path inside the output folder."""
    return os.path.join(OUT, *parts)

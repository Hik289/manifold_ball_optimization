"""README figure: Figure 1 of the paper as a PNG (assets/correlationadam_overview.png, 3375 x 1472 px).

Runs figures/fig_method.py, which draws one CorrelationAdam iteration (text typeset by LaTeX, so TeX and dvipng
are needed), and saves the same figure at 500 dpi.

    python figures/readme_overview.py            # writes assets/correlationadam_overview.png
"""
import os
import runpy

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), 'assets', 'correlationadam_overview.png')

if __name__ == '__main__':
    fig = runpy.run_path(os.path.join(HERE, 'fig_method.py'), run_name='fig_method')['fig']
    fig.savefig(OUT, dpi=500)
    print('wrote', OUT)

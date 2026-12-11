"""README figure: Figure 1 of the paper as a PNG (assets/balm_overview.png, 3400 px wide).

Runs figures/fig_method.py, which writes the figure as TikZ and compiles it with pdflatex, and rasterizes
figures/out/fig_method.pdf with PyMuPDF (pip install pymupdf) or, without it, with pdftoppm from Poppler.

    python figures/readme_overview.py            # writes assets/balm_overview.png
"""
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PDF = os.path.join(HERE, 'out', 'fig_method.pdf')
PNG = os.path.join(ROOT, 'assets', 'balm_overview.png')
WIDTH = 3400   # pixels

if __name__ == '__main__':
    subprocess.run([sys.executable, os.path.join(HERE, 'fig_method.py')], check=True)
    try:
        import pymupdf
        page = pymupdf.open(PDF)[0]
        page.get_pixmap(dpi=round(72 * WIDTH / page.rect.width), alpha=False).save(PNG)
    except ImportError:
        if shutil.which('pdftoppm') is None:
            sys.exit('needs PyMuPDF (pip install pymupdf) or pdftoppm (Poppler)')
        subprocess.run(['pdftoppm', '-png', '-singlefile', '-scale-to-x', str(WIDTH), '-scale-to-y', '-1',
                        PDF, PNG[:-4]], check=True)
    print('wrote', os.path.relpath(PNG, ROOT))

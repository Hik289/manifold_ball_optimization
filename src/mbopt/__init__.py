"""mbopt: MoebiusAdam and the geometry of the matrix ball {W : ||W||_2 < 1}.

    from mbopt import MobiusAdam
    opt = MobiusAdam([W], lr=1e-2)          # W: a weight with ||W||_2 < 1

ball.py   square-root factors, Exp_0 / Log_0, Moebius chart and addition, invariant distance
optim.py  MobiusAdam, a Riemannian heavy-ball method, and the constraint-handling baselines
"""
from .ball import *
from .optim import *

__version__ = "0.1.0"

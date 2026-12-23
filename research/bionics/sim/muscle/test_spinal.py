# -*- coding: utf-8 -*-
"""肌肉分擔求解器對照 scipy 的有界最小二乘（python test_spinal.py）。"""
import numpy as np
from scipy.optimize import lsq_linear
from spinal import share

g = np.random.default_rng(0); worst = 0.0
for k in range(400):
    nm, nt = [(7, 2), (11, 4)][k % 2]; R = g.normal(size=(nm, nt)) * .02; cap = g.uniform(100, 500, nm); tau = g.normal(size=nt) * 4
    x = share(R, tau, cap, np.full(nm, .03), np.zeros(nm), 4000.)
    A = np.vstack([np.eye(nm), np.sqrt(4000) * (R * cap[:, None]).T]); b = np.r_[np.zeros(nm), np.sqrt(4000) * tau]
    f = lambda v: np.square(A @ v - b).sum(); z = f(lsq_linear(A, b, (.03, 1), tol=1e-12).x); worst = max(worst, (f(x) - z) / z)
print("worst relative objective gap vs scipy: %.2e" % worst); assert worst < 1e-2

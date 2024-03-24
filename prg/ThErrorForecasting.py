#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import typing

import pprint
pp = pprint.PrettyPrinter(width=40)

from settings.plot_settings import *
from settings.constantes import *
from tools.Param_PGKalman1D_mean0_var1 import Param_PGKalman1D_mean0_var1



if __name__ == '__main__':
    
    verbose = 1

    # Paramètres des figures 2 et 3
    a = 0.9
    b = -0.2
    c = a*b*b
    d = a*b
    e = a*b-0.4

    # Paramètres des figures 4 et 5
    # a = 0.9
    # b = -0.2
    # c = a*b*b
    # d = a*b-0.2 # seule différence ici
    # e = a*b-0.4
    
    # Paramètres erronés
    # a, b, c, d, e = 10, 0, 0, -3., 0
    
    Param_PGK_PMM = Param_PGKalman1D_mean0_var1(a=a, b=b, c=c, d=d, e=e, verbose=verbose)
    print(Param_PGK_PMM)
    pp.pprint(Param_PGK_PMM.get_A())
    print('HMM ? ', Param_PGK_PMM.is_MatCov_HMM())
    
    Param_PGK_HMM = Param_PGKalman1D_mean0_var1(a=a, b=b, c=a*b*b, d=a*b, e=a*b, verbose=verbose)
    print(Param_PGK_HMM)
    print('HMM ? ', Param_PGK_HMM.is_MatCov_HMM())
    
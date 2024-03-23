#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import argparse
import pickle
import pprint
pp = pprint.PrettyPrinter(width=40)

# import matplotlib.pyplot as plt
# import numpy  as np
# import pandas as pd
# import xlsxwriter

from settings.plot_settings import *
from settings.constantes    import *

import tools.read_file         as rf
from tools.Param_PGKalman1D_mean0_var1 import Param_PGKalman1D_mean0_var1



class PGKalman1D_mean0_var1:

    def __init__(self, racine, repobase, verbose):

        self.data_dir = os.path.join(racine, repobase)
        self.repobase = repobase
        self.verbose  = verbose

        self.plot_dir = rf.set_dir(self.data_dir, 'Plot')
        # print('self.plot_dir=', self.plot_dir)



if __name__ == '__main__':

    #-------------------------- PARSER d'OTPION -----------------------#
    parser = argparse.ArgumentParser(description='Pariwise Gaussion Kalman Filter - 1D, mean 0, var 1.')
    addParseToParser(parser, ['repobase'])
    args = parser.parse_args()

    racine   = './data'
    repobase = args.repobase
    verbose  = args.verbose
    if verbose>1 : print('args=', args)
    plot     = args.plot
 
    #--------------------------- ALGORITHM ----------------------#

    # répertoire de données
    data_dir  = os.path.join(racine, repobase)
    print('data_dir=', data_dir)
   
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
    
    # Model paramerters
    Param_PGK_PMM = Param_PGKalman1D_mean0_var1(a=a, b=b, c=c, d=d, e=e, verbose=verbose)
    # print(Param_PGK_PMM)
    # pp.pprint(Param_PGK_PMM.get_A())
    # print('HMM ? ', Param_PGK_PMM.is_MatCov_HMM())

    
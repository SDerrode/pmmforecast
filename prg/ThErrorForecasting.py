#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import typing
import argparse

import numpy  as np

import tools.read_file                    as    rf
from   settings.constantes                import *
from   tools.plot                         import *
from   tools.Param_PMMKalman1D_mean0_var1 import Param_PMMKalman1D_mean0_var1

class ThMSE_PMM_mean0_var1:

    def __init__(self, racine: str, repobase : str, saveFigures: bool, verbose: int) -> None:

        self.data_dir    = os.path.normpath(os.path.join(racine, repobase))
        self.repobase    = repobase
        self.saveFigures = saveFigures
        self.verbose     = verbose
        self.plot_dir = rf.set_dir(self.data_dir, 'Plot')
        # print('self.data_dir=', self.data_dir)
        # print('self.plot_dir=', self.plot_dir)

def Experiment(paramFilter:Param_PMMKalman1D_mean0_var1, paramPredict:Param_PMMKalman1D_mean0_var1, \
                    nbsamples:int, indStartPredict:int, strparam:str, verbose: int) -> tuple[float, float]:

    strFilter  = 'PMM'
    if paramFilter.is_MatCov_HMM():  strFilter  = 'HMM'
    strPredict = 'PMM'
    if paramPredict.is_MatCov_HMM(): strPredict = 'HMM'
    
    print('TOTOTOTOTO')


if __name__ == '__main__':
    
    # python prg/ThErrorForecasting.py --nbsamples 100 --indStartPredict 90 --saveFigures --without2sigma  --verbose 2

    #-------------------------- PARSER d'OPTIONS -----------------------#
    parser = argparse.ArgumentParser(description='Theoretical MSE for Pairwise Gaussion Kalman Filter - 1D, mean 0, var 1.')
    addParseToParser(parser, ['repobase', 'nbsamples', 'indStartPredict', 'saveFigures', 'without2sigma'])
    args   = parser.parse_args()

    racine          = ''
    repobase        = args.repobase
    nbsamples       = args.nbsamples
    indStartPredict = args.indStartPredict
    saveFigures     = args.saveFigures
    without2sigma   = args.without2sigma
    verbose         = args.verbose
    if verbose>1: print('args=', args)

    print('nbsamples       =', nbsamples)
    print('indStartPredict =', indStartPredict)
    print('verbose         =', verbose)

    #--------------------------- ALGORITHM ----------------------#

    # Paramètres des figures 2 et 3 du papier Escudier et al 2023
    a, b = 0.9, -0.2
    c, d, e = a*b*b, a*b, a*b-0.4
    strparam = r'$a=0.9,b=-0.2,c=ab^2,d=ab,e=ab-0.4$'

    # Paramètres des figures 4 et 5 du papier Escudier et al 2023
    # a, b = 0.9, -0.2
    # c, d, e = a*b*b, a*b-0.2, a*b-0.4
    # strparam = r'$a=0.9,b=-0.2,c=ab^2,d=ab-0.2,e=ab-0.4$'

    # Modèle HMM
    # a, b = 0.9, -0.2
    # c, d, e = a*b*b, a*b, a*b
    # strparam = r'$a=0.9,b=-0.2,c=ab^2,d=ab,e=ab$'


    # 1. Models definition (set the parameters)
    Param_PMM = Param_PMMKalman1D_mean0_var1(a=a, b=b, c=c,     d=d,   e=e)
    Param_HMM = Param_PMMKalman1D_mean0_var1(a=a, b=b, c=a*b*b, d=a*b, e=a*b)

    # Objet réunissant tous les calculs sur un PMMalman 1D de moyenne 0 et variance 1
    aThMSE_PMM_mean0_var1 = ThMSE_PMM_mean0_var1(racine, repobase, saveFigures, verbose)
    
    # Experiment PMM filter and PMM forecasting
    Experiment(Param_PMM, Param_PMM, nbsamples, indStartPredict, strparam, verbose)

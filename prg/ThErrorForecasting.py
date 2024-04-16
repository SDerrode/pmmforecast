#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import typing
import argparse

import pprint
pp = pprint.PrettyPrinter(width=40)

import numpy  as np

import tools.read_file                    as    rf
from   settings.constantes                import *
from   tools.plot                         import *
from   tools.Param_PMMKalman1D_mean0_var1 import Param_PMMKalman1D_mean0_var1

class ThMSE_PMM_mean0_var1:

    def __init__(self, racine: str, repobase : str, paramFilter:Param_PMMKalman1D_mean0_var1, paramPredict:Param_PMMKalman1D_mean0_var1,\
                            nbsamples:int, indStartPredict:int, saveFigures: bool, verbose: int) -> None:

        self.data_dir        = os.path.normpath(os.path.join(racine, repobase))
        self.repobase        = repobase
        self.nbsamples       = nbsamples
        self.paramFilter     = paramFilter
        self.paramPredict    = paramPredict
        self.indStartPredict = indStartPredict
        self.saveFigures     = saveFigures
        self.verbose         = verbose
        self.plot_dir        = rf.set_dir(self.data_dir, 'Plot')
        # print('self.data_dir=', self.data_dir)
        # print('self.plot_dir=', self.plot_dir)
        
        self.__AFilter    = paramFilter.get_A()
        self.__BBtFilter  = paramFilter.get_BBt()
        self.__APredict   = paramPredict.get_A()
        self.__BBtPredict = paramPredict.get_BBt()
        
        self.__aPMMKalman1D_mean0_var1 = PMMKalman1D_mean0_var1(racine, repobase, saveFigures, verbose)
        # ré-init de la seed du generateur alétoire pour avoir surement des séries différentes dans la boucle
        self.__aPMMKalman1D_mean0_var1.reinitSeed()
    
    def getGammann(self): # EQUATION #19
        generatorFilter = self.____aPMMKalman1D_mean0_var1.filterg(nbsamples, paramSimul, paramFilter)
        alpha_1 = self.__AFilter[0, 0]
        alpha_3 = self.__AFilter[1, 0]
        beta_2  = self.__BBtFilter[0, 1]
        beta_3  = self.__BBtFilter[1, 0]
        return (alpha_1*alpha_3) / (alpha_3*alpha_3)

    def calculThMSE_Filter(self, n:int):
        colPredict = np.zeros(shape=(self.indStartPredict+1))
        # print('n= ', n)
        
        if n == 0:
            # on applique #18
            colPredict[n] = 18.
        else :
            # on applique 19
            colPredict[n] = self.__getGammann()
            # on applique 20
            colPredict[n-1] = 20.
            for i in range(n-2, -1, -1):
                # on applique 21
                colPredict[i] = 21.

        return colPredict

    def calculThMSE_Predict(self):
        colPredict = np.zeros(shape=(self.indStartPredict+1))
        # on applique 23
        colPredict[self.indStartPredict] = 23.
        for i in range(self.indStartPredict-1, -1, -1):
            # on applique 24
            colPredict[i] = 24.

        return colPredict

def ThMSEg(aThMSE_PMM_mean0_var1: ThMSE_PMM_mean0_var1, nbsamples:int, indStartPredict:int):
    
    colonneVect = np.zeros(shape=(indStartPredict+1))
    for n in range(nbsamples):
        print('n=', n)
        if n < indStartPredict+1:
            print('FILTER')
            colonneVect = aThMSE_PMM_mean0_var1.calculThMSE_Filter(n)
        else :
            print('PREDICT')
            
            colonneVect = aThMSE_PMM_mean0_var1.calculThMSE_Predict()
    
        yield colonneVect

def Experiment(aThMSE_PMM_mean0_var1: ThMSE_PMM_mean0_var1, nbsamples:int, indStartPredict:int, strparam:str, verbose: int) -> tuple[float, float]:

    strFilter  = 'PMM'
    if paramFilter.is_MatCov_HMM():  strFilter  = 'HMM'
    strPredict = 'PMM'
    if paramPredict.is_MatCov_HMM(): strPredict = 'HMM'
    
    tabTheInstantMSE  = np.zeros(shape=(indStartPredict+1, nbsamples))
    generatorColonnes = ThMSEg(aThMSE_PMM_mean0_var1, nbsamples, indStartPredict)
    for n in range(nbsamples):
        tabTheInstantMSE[:, n] = next(generatorColonnes)

    print('tabTheInstantMSE=')
    pp.pprint(tabTheInstantMSE)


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
    aThMSE_PMM_mean0_var1 = ThMSE_PMM_mean0_var1(racine, repobase, Param_PMM, Param_PMM, nbsamples, indStartPredict, saveFigures, verbose)
    
    # Experiment PMM filter and PMM forecasting
    Experiment(aThMSE_PMM_mean0_var1, nbsamples, indStartPredict, strparam, verbose)

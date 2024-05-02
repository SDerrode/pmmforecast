#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import typing
import argparse
import secrets # pour le générateur aléatoire

import numpy as np

from   settings.parser  import *
from   tools.Param_PMM  import Param_PMM, Generator_Param_PMM
import tools.read_file  as rf

class PMM_Simul_1D:

    def __init__(self) -> None:
        self.generateNewSeed() # cle pour la génération de nombres aléatoires

    def getSeed(self) -> int:
        return self.Seed
    def setSeed(self, sKey) -> None:
        self.Seed = sKey
        self.rng  = np.random.default_rng(self.Seed)
    def generateNewSeed(self):
        self.Seed = secrets.randbits(128)
        # self.Seed = 123456789
        self.rng  = np.random.default_rng(self.Seed)
        return self.Seed
        
    def simulg(self, nbsamples:int, paramSimul:Param_PMM) -> tuple[float, float]:

        # the first one
        znp1 = self.rng.multivariate_normal(paramSimul.get_Mu0(), paramSimul.get_Gamma0(), 1, check_valid='warn')[0]
        yield znp1

        # the following
        for n in range(1, nbsamples):
            wnp1 = self.rng.multivariate_normal(paramSimul.get_MuNoise(), paramSimul.get_GammaNoise(), 1, check_valid='warn')[0]
            znp1 = paramSimul.get_A().dot(znp1) + paramSimul.get_B().dot(wnp1)
            yield znp1

def Experiment(aPMM_Simul_1D:PMM_Simul_1D, paramSimul:Param_PMM, nbsamples:int, strparamValue:str, verbose: int) -> None:
    
    strSimul = 'PMM'
    if paramSimul.is_MatCov_HMM(): strSimul   = 'HMM'

    t = range(0, nbsamples)

    # Simulation of data according to the model
    generatorSimul = aPMM_Simul_1D.simulg(nbsamples, paramSimul)
    # for x, y in generatorSimul:
    #     print('x simul=', x, ', y simul=', y)
    tabSimul = np.array([list(ele) for ele in list(generatorSimul)])

   
if __name__ == '__main__':
    
    """
    python prg/PMM_Simul1D.py --nbsamples 100 --verbose 2
    """
    
    #-------------------------- PARSER d'OPTIONS -----------------------#
    parser = argparse.ArgumentParser(description='Simulating PMM data - 1D, mean 0, var 1.')
    addParseToParser(parser, ['nbsamples'])
    args   = parser.parse_args()

    nbsamples       = args.nbsamples
    verbose         = args.verbose
    if verbose>1: print('args=', args)

    if verbose>0:
        print('nbsamples =', nbsamples)
        print('verbose   =', verbose)

    #--------------------------- ALGORITHM ----------------------#

    # Modele PMM et HMM par numéro et par exemple
    iParamPMM    = Generator_Param_PMM(paramsetnumber=0) 
    geniParamPMM = iParamPMM.getnextparams()
    aParam_PMM   = next(geniParamPMM)
    print('HMM ? ', aParam_PMM.is_MatCov_HMM())
    
    a, b, c, d, e = aParam_PMM.get_abcde()
    iParamHMM    = Generator_Param_PMM(param=(a, b, a*b*b, a*b, a*b))
    geniParamHMM = iParamHMM.getnextparams()
    aParam_HMM   = next(geniParamHMM)
    print('HMM ? ', aParam_HMM.is_MatCov_HMM())

    if aParam_PMM.is_GammaOK()==False or aParam_HMM.is_GammaOK()==False:
        print('Simul Unacceptable model! --> EXIT')
        exit(1)
    strparamValue = aParam_PMM.get_abcde_Str()

    # Objet réunissant tous les calculs sur un PMM 1D de moyenne 0 et variance 1
    aPMM_Simul_1D = PMM_Simul_1D()

    Experiment(aPMM_Simul_1D, aParam_PMM, nbsamples, strparamValue, verbose)
    aPMM_Simul_1D.setSeed(aPMM_Simul_1D.getSeed())
    Experiment(aPMM_Simul_1D, aParam_HMM, nbsamples, strparamValue, verbose)

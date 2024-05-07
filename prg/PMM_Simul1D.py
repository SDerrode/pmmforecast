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

    def simulg(self, paramSimul:Param_PMM, nbsamples:int) -> tuple[float, float]:
        # the first one
        znp1 = self.rng.multivariate_normal(paramSimul.get_Mu0(), paramSimul.get_Gamma0(), 1, check_valid='warn')[0]
        yield znp1

        # the following
        A          = paramSimul.get_A()
        B          = paramSimul.get_B()
        MuNoise    = paramSimul.get_MuNoise()
        GammaNoise = paramSimul.get_GammaNoise()
        tabwnp1    = self.rng.multivariate_normal(MuNoise, GammaNoise, nbsamples, check_valid='warn')
        for n in range(1, nbsamples):
            znp1 = A.dot(znp1) + B.dot(tabwnp1[n])
            yield znp1

if __name__ == '__main__':
    
    nbsamples = 100
    
    a, b = 0.9, -0.2
    tupleparam = (a, b, a*b*b, a*b, a*b-0.4)
    aParam_PMM = Param_PMM(*(tupleparam))
    aPMM_Simul_1D = PMM_Simul_1D()
   
    generatorSimul = aPMM_Simul_1D.simulg(aParam_PMM, nbsamples)
    listeZ = [ele for ele in list(generatorSimul)]
    print(listeZ)
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import typing
import argparse
import secrets # pour le générateur aléatoire

from tqdm import tqdm
import concurrent.futures

import numpy as np

from   settings.parser  import *
from   tools.Param_PMM  import Param_PMM, checkTh_PMM_HMM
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
        # print(paramSimul.get_Mu0())
        # print(paramSimul.get_Gamma0())
        znp1 = self.rng.multivariate_normal(paramSimul.get_Mu0(), paramSimul.get_Gamma0(), 1, check_valid='warn')[0]
        # znp1 = (2, 2)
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


def oneExperiment(aParam_PMM, nbsamples):
    
    aPMM_Simul_1D   = PMM_Simul_1D()
    generatorSimul  = aPMM_Simul_1D.simulg(aParam_PMM, nbsamples)
    listeZ = np.array([ele for ele in list(generatorSimul)])
    meanXech, meanYech = listeZ.mean(axis=0)
    return meanXech, meanYech


if __name__ == '__main__':
    
    nbsamples = 1000000
    nbExp     = 10
    
    # a, b = 0.9, -0.2
    # ListeTupleToConsider = [(a, b, a*b*b, a*b, a*b-0.4)]
    # ListeTupleToConsider = [(a, b, a*b*b, a*b-0.2, a*b-0.4)]
    # ListeTupleToConsider = [(0.6000000000000001, 0.2, 0.0, 0.8, 0.8)] #11.613509023181257, -1, (0.6000000000000001, 0.2, 0.0, 0.8, 0.8), False, (0.6000000000000001, 0.2, 0.024000000000000007, 0.12000000000000002, 0.12000000000000002)
    # ListeTupleToConsider = [(0.6000000000000001, 0.4, 0.0, 0.2, 0.2)] #0.02017793627272023, 0.0017366176515231477, 0, (0.6000000000000001, 0.4, 0.0, 0.2, 0.2), False, (0.6000000000000001, 0.4, 0.09600000000000003, 0.24000000000000005, 0.24000000000000005)
    ListeTupleToConsider = [(0.8181818181818182, 0.36363636363636365, 0.2727272727272727, 0.7272727272727273, 0.7272727272727273)] #12.013671997831946, 28.561373179964043, -1, (0.8181818181818182, 0.36363636363636365, 0.2727272727272727, 0.7272727272727273, 0.7272727272727273), False, (0.8181818181818182, 0.36363636363636365, 0.1081893313298272, 0.2975206611570248, 0.2975206611570248)

    listParamPMMHMM = []
    for tupleparam in list(ListeTupleToConsider):
        aParam_PMM, aParam_HMM = checkTh_PMM_HMM(*(tupleparam))
        if aParam_PMM != None:
            listParamPMMHMM.append((aParam_PMM, aParam_HMM))
            # print('aParam_PMM=', aParam_PMM)
            # print('aParam_HMM=', aParam_HMM)
    strparamPMM = ''
    if len(list(listParamPMMHMM)) == 0:
        print('Aucun tuple à considérer ! --> EXIT')
        exit(1)
    elif len(list(listParamPMMHMM)) == 1:
        strparamPMM = listParamPMMHMM[0][0].get_abcde_Str()

    # Loop on experiments for mean results
    list_MeanX = []
    list_MeanY = []
    with tqdm(total=nbExp) as pbar:
        with concurrent.futures.ProcessPoolExecutor() as executor:
            future_to_exp = {executor.submit(oneExperiment, listParamPMMHMM[0][0], nbsamples) : numExp for numExp in range(nbExp)}
            for future in concurrent.futures.as_completed(future_to_exp):
                numExp = future_to_exp[future]
                try:
                    tupleResult = future.result()
                    pbar.update(1)
                except Exception as exc:
                    print('Exp %r generated an exception: %s' % (numExp, exc))
                else:
                    list_MeanX.append(tupleResult[0])
                    list_MeanY.append(tupleResult[1])

    print('mean MeanX=', np.mean(list_MeanX))
    print('mean MeanY=', np.mean(list_MeanY))
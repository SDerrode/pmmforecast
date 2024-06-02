#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import typing
import argparse

import pprint as pp

from tqdm import tqdm
import concurrent.futures

import numpy  as np

import tools.read_file as    rf
from   settings.parser import *
from   tools.plot      import Plots
from   tools.Param_PMM import Param_PMM, checkTh_PMM_HMM, check_CovMatrix
from   PMM_Simul1D     import PMM_Simul_1D


class PMM_Filter_1D:

    def __init__(self, aPMM_Filter_1D_HMM, paramFilter, paramSimul, nbsamples) -> None:
        self.aPMM_Filter_1D_HMM = aPMM_Filter_1D_HMM
        self.paramFilter        = paramFilter
        self.paramSimul         = paramSimul
        self.nbsamples          = nbsamples
        self.__aPMM_Simul_1D    = PMM_Simul_1D()
    def generateNewSeed(self):
        return self.__aPMM_Simul_1D.generateNewSeed()
    def setSeed(self, Key):
        self.__aPMM_Simul_1D.setSeed(Key)

    # generateur pour la variance
    def VARfilterg(self):

        alpha_1 = self.paramFilter.get_alpha_1()
        alpha_3 = self.paramFilter.get_alpha_3()
        A13A13T = np.array([[alpha_1*alpha_1, alpha_1*alpha_3], [alpha_1*alpha_3, alpha_3*alpha_3]])
        BBt     = self.paramFilter.get_BBt()
        for n in range(0, self.nbsamples):
            if n==0: Snp1 = self.paramFilter.get_Gamma0()
            else:    Snp1 = VARfilternp1 * A13A13T + BBt 
            VARfilternp1 = Snp1[0, 0]-Snp1[0, 1]**2/Snp1[1, 1]
            yield VARfilternp1, Snp1

    def filterg(self) -> tuple[float, float, float, float, np.ndarray]:
        
        # depuis la page 5 du papier http://www-public.int-evry.fr/~pieczyn/A61.pdf
        A13 = self.paramFilter.get_A13lig()
        A24 = self.paramFilter.get_A24lig()
        BBt = self.paramFilter.get_BBt()
        
        # generateur sur le simulateur des données complètes
        generatorSimul     = self.__aPMM_Simul_1D.simulg(self.paramSimul, self.nbsamples)
        # generateur variance du filtre
        generatorVarFilter = self.VARfilterg(vparamFilter, nself.bsamples)

        for n in range(0, self.nbsamples):
            if n==0: m = self.paramFilter.get_Mu0()
            else:    m = A13*Efilternp1 + A24*ynp1
            xnp1, ynp1         = next(generatorSimul)
            VARfilternp1, Snp1 = next(generatorVarFilter)
            Efilternp1         = Snp1[0,1]/Snp1[1,1]*(ynp1-m[1]) + m[0] 
            # if isinstance(Efilternp1, complex):
            #     raise Exception('ComplexException '+paramFilter.get_abcde_Str())
            yield xnp1, ynp1, Efilternp1, VARfilternp1, Snp1

def Experiment(aPMM_Filter_1D:PMM_Filter_1D, paramSimul:Param_PMM, paramFilter:Param_PMM, nbsamples:int) -> tuple[float, np.ndarray]:

    # Simulation and filtering of data according to the model
    generatorFilter = aPMM_Filter_1D.filterg(paramSimul, paramFilter, nbsamples)
    tabFilter       = np.array([list(ele[0:4]) for ele in list(generatorFilter)])
    # mseFilter = (np.square(tabFilter[:, 2]-tabFilter[:, 0])).mean()
    # mseFilter = mean_squared_error(tabFilter[:, 2], tabFilter[:, 0])
    # mseFilter = np.square(np.subtract(tabFilter[:, 2], tabFilter[:, 0])).mean()
    # print('mseFilter=', mseFilter)

    return np.square(tabFilter[:, 2]-tabFilter[:, 0])

def oneExperiment(aParam_PMM: Param_PMM, aParam_HMM:Param_PMM, nbsamples:int) -> tuple[float, np.ndarray, float, np.ndarray] :

    # on reinit la clé avec la même valeur
    aPMM_Filter_1D_HMM = PMM_Filter_1D(aPMM_Filter_1D_HMM, aParam_PMM, aParam_HMM, nbsamples)
    seed = aPMM_Filter_1D_HMM.generateNewSeed()
    HMM_tabMSEInstantFilter = Experiment()
    
    aPMM_Filter_1D_PMM = PMM_Filter_1D()
    aPMM_Filter_1D_PMM.setSeed(seed)
    PMM_tabMSEInstantFilter = Experiment()

    return PMM_tabMSEInstantFilter, HMM_tabMSEInstantFilter


if __name__ == '__main__':
    
    """
    python prg/PMM_Filter1D.py --nbsamples 80 --verbose 2
    python prg/PMM_Filter1D.py --nbsamples 80 --verbose 0 --nbExp 500
    """

    #-------------------------- PARSER d'OPTIONS -----------------------#
    parser = argparse.ArgumentParser(description='Filtering PMM data - 1D, mean 0, var 1.')
    addParseToParser(parser, ['repobase', 'nbsamples', 'with2sigma', 'nbExp'])
    args   = parser.parse_args()

    racine     = ''
    repobase   = args.repobase
    nbsamples  = args.nbsamples
    with2sigma = args.with2sigma
    nbExp      = args.nbExp
    verbose    = args.verbose
    if verbose>1: print('args=', args)

    if nbExp>3: 
        verbose = 0
    if nbsamples<1:
        print("The number of samples should be at least 1! --> EXIT")
        exit(1)

    print('nbsamples =', nbsamples)
    print('nbExp     =', nbExp)
    print('verbose   =', verbose)

    #--------------------------- ALGORITHM ----------------------#

    # a, b = 0.9, -0.2
    # ListeTupleToConsider = [(a, b, a*b*b, a*b-0.2, a*b-0.4)]
    # ListeTupleToConsider = [(0.6000000000000001, 0.2, 0.0, 0.8, 0.8)] #11.613509023181257, -1, (0.6000000000000001, 0.2, 0.0, 0.8, 0.8), False, (0.6000000000000001, 0.2, 0.024000000000000007, 0.12000000000000002, 0.12000000000000002)
    # ListeTupleToConsider = [(0.6000000000000001, 0.4, 0.0, 0.2, 0.2)] #0.02017793627272023, 0.0017366176515231477, 0, (0.6000000000000001, 0.4, 0.0, 0.2, 0.2), False, (0.6000000000000001, 0.4, 0.09600000000000003, 0.24000000000000005, 0.24000000000000005)
    # ListeTupleToConsider = [(0.8181818181818182, 0.36363636363636365, 0.2727272727272727, 0.7272727272727273, 0.7272727272727273)] #12.013671997831946, 28.561373179964043, -1, (0.8181818181818182, 0.36363636363636365, 0.2727272727272727, 0.7272727272727273, 0.7272727272727273), False, (0.8181818181818182, 0.36363636363636365, 0.1081893313298272, 0.2975206611570248, 0.2975206611570248)
    ListeTupleToConsider = [(0.5454545454545454, 0.2727272727272727, 0.09090909090909091, 0.9090909090909092, 0.9090909090909092)]
    # ListeTupleToConsider = [(0.5454545454545454, 0.2727272727272727, 0.04057099924868519, 0.14876033057851237, 0.14876033057851237)] # C'est le HMM du précédent!

    listParamPMMHMM = []
    for tupleparam in list(ListeTupleToConsider):
        aParam_PMM, aParam_HMM = checkTh_PMM_HMM(*(tupleparam))
        if aParam_PMM != None:
            listParamPMMHMM.append((aParam_PMM, aParam_HMM))
    strparamPMM = ''
    if len(listParamPMMHMM) == 0:
        print('Aucun tuple à considérer ! --> EXIT')
        exit(1)
    elif len(listParamPMMHMM) == 1:
        strparamPMM = listParamPMMHMM[0][0].get_abcde_Str()

    # tableaux pour les stats et les plot
    PMM_tabMSEInstantFilter = np.zeros(shape=(nbExp, nbsamples))
    HMM_tabMSEInstantFilter = np.zeros(shape=(nbExp, nbsamples))
    list_PMM_mseFilter = []
    list_HMM_mseFilter = []

    # Loop on experiments for mean results
    with tqdm(total=nbExp) as pbar:
        with concurrent.futures.ProcessPoolExecutor() as executor:
            future_to_exp = {executor.submit(oneExperiment, *listParamPMMHMM[0], nbsamples) : numExp for numExp in range(nbExp)}
            for future in concurrent.futures.as_completed(future_to_exp):
                numExp = future_to_exp[future]
                try:
                    tupleResult = future.result()
                    pbar.update(1)
                except Exception as exc:
                    print('Exp %r generated an exception: %s' % (numExp, exc))
                else:
                    list_PMM_mseFilter.append(tupleResult[0].mean())
                    PMM_tabMSEInstantFilter[numExp, :] = tupleResult[0]
                    list_HMM_mseFilter.append(tupleResult[1].mean())
                    HMM_tabMSEInstantFilter[numExp, :] = tupleResult[1]

    print('mean PMM_mseFilter = ', round(np.mean(list_PMM_mseFilter), 3))
    print('mean HMM_mseFilter = ', round(np.mean(list_HMM_mseFilter), 3))
    # print('var PMM_mseFilter  = ', round(np.var( list_PMM_mseFilter), 3))
    # print('var HMM_mseFilter  = ', round(np.var( list_HMM_mseFilter), 3))
    
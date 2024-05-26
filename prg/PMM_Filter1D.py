#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import typing
import argparse

from tqdm import tqdm
import concurrent.futures

import numpy  as np

import tools.read_file as    rf
from   settings.parser import *
from   tools.plot      import Plots
from   tools.Param_PMM import Param_PMM, checkTh_PMM_HMM, check_CovMatrix
from   PMM_Simul1D     import PMM_Simul_1D


class PMM_Filter_1D:

    def __init__(self) -> None:
        # Objet réunissant tous les calculs sur un PMM 1D de moyenne 0 et variance 1
        self.aPMM_Simul_1D = PMM_Simul_1D()

    # generateur pour la variance
    def VARfilterg(self, paramFilter, nbsamples):
        A13 = paramFilter.get_A13() # orientation colonne
        BBt = paramFilter.get_BBt()
        
        # le premier
        Snp1         = paramFilter.get_Gamma0()
        VARfilternp1 = Snp1[0, 0]-Snp1[0, 1]/Snp1[1, 1]*Snp1[1, 0] #Snp1[0, 0]
        yield VARfilternp1, Snp1
        
        # les suivants
        for n in range(1, nbsamples):
            Snp1         = np.dot(A13, VARfilternp1*A13.T) + BBt    # Eq 2.7
            # vérification que Snp1 est bien une matrice de covariance
            OkCov = check_CovMatrix(Snp1)
            if not OkCov:
                print('Snp1=', Snp1)
                w, v = np.linalg.eig(Snp1)
                print('eig values=', w/sum(w))
                print('eig vectors=', v)
                input('attente')
            VARfilternp1 = Snp1[0, 0]-Snp1[0, 1]/Snp1[1, 1]*Snp1[1, 0]
            yield VARfilternp1, Snp1

    def filterg(self, paramSimul: Param_PMM, paramFilter: Param_PMM, nbsamples: int) -> tuple[float, float, float, float, np.ndarray]:
        
        # depuis la page 5 du papier http://www-public.int-evry.fr/~pieczyn/A61.pdf
        A13 = paramFilter.get_A13() # orientation colonne
        A24 = paramFilter.get_A24() # orientation colonne
        BBt = paramFilter.get_BBt()
        
        # generateur sur le simulateur des données complètes
        generatorSimul     = self.aPMM_Simul_1D.simulg(paramSimul, nbsamples)
        # generateur variance du filtre
        generatorVarFilter = self.VARfilterg(paramFilter, nbsamples)

        # the first
        m                  = paramFilter.get_Mu0()
        xnp1, ynp1         = next(generatorSimul)
        VARfilternp1, Snp1 = next(generatorVarFilter)
        Efilternp1         = Snp1[0, 1]/Snp1[1, 1]*(ynp1-m[1]) + m[0]
        if isinstance(Efilternp1, complex):
            raise Exception('ComplexException '+paramFilter.get_abcde_Str())
        yield xnp1, ynp1, Efilternp1, VARfilternp1, Snp1
        
        # the following
        for n in range(1, nbsamples):
            m                  = A13*Efilternp1 + A24*ynp1                                           # Eq 2.6
            xnp1, ynp1         = next(generatorSimul)
            VARfilternp1, Snp1 = next(generatorVarFilter)
            Efilternp1         = Snp1[0, 1]/Snp1[1, 1]*(ynp1-m[1, 0]) + m[0, 0]                     # Eq 2.8
            if isinstance(Efilternp1, complex):
                raise Exception('ComplexException '+paramFilter.get_abcde_Str())
            yield xnp1, ynp1, Efilternp1, VARfilternp1, Snp1

def Experiment(aPMM_Filter_1D:PMM_Filter_1D, paramSimul:Param_PMM, paramFilter:Param_PMM, nbsamples:int) -> tuple[float, np.ndarray]:

    strSimul   = 'PMM'
    if paramSimul.is_MatCov_HMM():   strSimul   = 'HMM'
    strFilter  = 'PMM'
    if paramFilter.is_MatCov_HMM():  strFilter  = 'HMM'

    # Simulation and filtering of data according to the model
    generatorFilter = aPMM_Filter_1D.filterg(paramSimul, paramFilter, nbsamples)
    tabFilter = np.array([list(ele[0:4]) for ele in list(generatorFilter)])
    mseFilter = (np.square(tabFilter[:, 2]-tabFilter[:, 0])).mean()

    return mseFilter, np.square(tabFilter[:, 2]-tabFilter[:, 0])

def oneExperiment(aPMM_Filter_1D, aParam_PMM, aParam_HMM, nbsamples):
    
    seed = aPMM_Filter_1D.aPMM_Simul_1D.generateNewSeed()
    PMM_PMM_mseFilter, PMM_PMM_tabMSEInstantFilter = \
        Experiment(aPMM_Filter_1D, aParam_PMM, aParam_PMM, nbsamples)

    # on reinit la clé avec la même valeur
    aPMM_Filter_1D.aPMM_Simul_1D.setSeed(seed)
    PMM_HMM_mseFilter, PMM_HMM_tabMSEInstantFilter = \
        Experiment(aPMM_Filter_1D, aParam_PMM, aParam_HMM, nbsamples)

    return PMM_PMM_mseFilter, PMM_PMM_tabMSEInstantFilter, PMM_HMM_mseFilter, PMM_HMM_tabMSEInstantFilter


if __name__ == '__main__':
    
    """
    python prg/PMM_Filter1D.py --nbsamples 80 --verbose 2 --plot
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
    ListeTupleToConsider = [(0.8181818181818182, 0.36363636363636365, 0.2727272727272727, 0.7272727272727273, 0.7272727272727273)] #12.013671997831946, 28.561373179964043, -1, (0.8181818181818182, 0.36363636363636365, 0.2727272727272727, 0.7272727272727273, 0.7272727272727273), False, (0.8181818181818182, 0.36363636363636365, 0.1081893313298272, 0.2975206611570248, 0.2975206611570248)

    listParamPMMHMM = []
    for tupleparam in list(ListeTupleToConsider):
        aParam_PMM, aParam_HMM = checkTh_PMM_HMM(*(tupleparam))
        if aParam_PMM != None:
            listParamPMMHMM.append((aParam_PMM, aParam_HMM))
    strparamPMM = ''
    if len(list(listParamPMMHMM)) == 0:
        print('Aucun tuple à considérer ! --> EXIT')
        exit(1)
    elif len(list(listParamPMMHMM)) == 1:
        strparamPMM = listParamPMMHMM[0][0].get_abcde_Str()

    # tableaux pour les stats et les plot
    PMM_PMM_tabMSEInstantFilter = np.zeros(shape=(nbExp, nbsamples))
    PMM_HMM_tabMSEInstantFilter = np.zeros(shape=(nbExp, nbsamples))
    list_PMM_PMM_mseFilter = []
    list_PMM_HMM_mseFilter = []

    # Objet réunissant tous les calculs sur un PMM 1D de moyenne 0 et variance 1
    aPMM_Filter_1D = PMM_Filter_1D()

    # Loop on experiments for mean results
    with tqdm(total=nbExp) as pbar:
        with concurrent.futures.ProcessPoolExecutor() as executor:
            future_to_exp = {executor.submit(oneExperiment, aPMM_Filter_1D, *listParamPMMHMM[0], nbsamples) : numExp for numExp in range(nbExp)}
            for future in concurrent.futures.as_completed(future_to_exp):
                numExp = future_to_exp[future]
                try:
                    tupleResult = future.result()
                    pbar.update(1)
                except Exception as exc:
                    print('Exp %r generated an exception: %s' % (numExp, exc))
                else:
                    list_PMM_PMM_mseFilter.append( tupleResult[0])
                    PMM_PMM_tabMSEInstantFilter[numExp, :] = tupleResult[1]
                    list_PMM_HMM_mseFilter.append( tupleResult[2])
                    PMM_HMM_tabMSEInstantFilter[numExp, :] = tupleResult[3]

    print('mean PMM_PMM_mseFilter  = ', round(np.mean(list_PMM_PMM_mseFilter ), 3))
    print('mean PMM_HMM_mseFilter  = ', round(np.mean(list_PMM_HMM_mseFilter ), 3))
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
from   tools.Param_PMM import Param_PMM, Generator_Param_PMM
from   PMM_Simul1D     import PMM_Simul_1D

class PMM_Filter_1D:

    def __init__(self) -> None:
        # Objet réunissant tous les calculs sur un PMM 1D de moyenne 0 et variance 1
        self.aPMM_Simul_1D = PMM_Simul_1D()

    # generateur pour la variance
    def VARfilterg(self, N, paramFilter):
        A13 = paramFilter.get_A()[:, 0][:, np.newaxis] # orientation colonne
        BBt = paramFilter.get_BBt()
        
        # le premier
        n=0
        VARfilternp1 = paramFilter.get_Gamma0()[0, 0]
        yield VARfilternp1
        # les suivants
        for n in range(1, N):
            S = np.dot(A13, np.dot(VARfilternp1, A13.T)) + BBt    # Eq 2.7
            VARfilternp1 = S[0,0]-S[0,1]/S[1,1]*S[1,0]
            yield VARfilternp1

    def filterg(self, nbsamples: int, paramSimul: Param_PMM, paramFilter: Param_PMM) -> tuple[float, float, float, float]:
        
        # depuis la page 5 du papier http://www-public.int-evry.fr/~pieczyn/A61.pdf
        generatorSimul = self.aPMM_Simul_1D.simulg(nbsamples, paramSimul)

        A13 = paramFilter.get_A()[:, 0][:, np.newaxis] # orientation colonne
        A24 = paramFilter.get_A()[:, 1][:, np.newaxis] # orientation colonne
        BBt = paramFilter.get_BBt()
        
        # generateur variance du filtre
        generator_s2 = self.VARfilterg(nbsamples, paramFilter)

        # the first
        xnp1, ynp1   = next(generatorSimul)
        Efilternp1   = paramFilter.get_Mu0()[0]
        VARfilternp1 = next(generator_s2)
        yield xnp1, ynp1, Efilternp1, VARfilternp1
        
        # the following
        for n in range(1, nbsamples):
            # Parameters for Zn+1 | Y1^n Gaussian law (prediction)
            m = A13*Efilternp1 + A24*ynp1                                              # Eq 2.6
            S = np.dot(A13, np.dot(VARfilternp1, A13.T)) + BBt                      # Eq 2.7
            # New  observation data ynp1 is arriving
            xnp1, ynp1 = next(generatorSimul)
            # Parameters for Xnp1 | Y1^np1 Gaussian law (filter)
            Efilternp1      = S[0,1]/S[1,1]*(ynp1-m[1,0]) + m[0,0]                     # Eq 2.8
            VARfilternp1 = next(generator_s2)
            
            yield xnp1, ynp1, Efilternp1, VARfilternp1

def Experiment(aPMM_Filter_1D:PMM_Filter_1D, paramSimul:Param_PMM, paramFilter:Param_PMM, \
                    nbsamples:int, numExp:int, verbose: int) -> tuple[float, float]:
    
    strSimul   = 'PMM'
    if paramSimul.is_MatCov_HMM():   strSimul   = 'HMM'
    strFilter  = 'PMM'
    if paramFilter.is_MatCov_HMM():  strFilter  = 'HMM'

    t = range(0, nbsamples)
    
    # 3. Simulation and filtering of data according to the model
    generatorFilter = aPMM_Filter_1D.filterg(nbsamples, paramSimul=paramSimul, paramFilter=paramFilter)
    # for xsimul, ysimul, xfilter, sigma2filter in generatorFilter:
    #     print('x simul=', xsimul, ', y simul=', ysimul, ', xfilter=', xfilter, ', sigma2filter=', sigma2filter)
    tabFilter = np.array([list(ele) for ele in list(generatorFilter)])
    mseFilter = (np.square(tabFilter[:, 2]-tabFilter[:, 0])).mean()
    if verbose>0: print('  mse ' + strFilter + ' filter  = ', mseFilter)
   
    return mseFilter, np.square(tabFilter[:, 2]-tabFilter[:, 0])

def oneExperiment(aPMM_Filter_1D, aParam_PMM, aParam_HMM, nbsamples):
    
    ################################################################################################
    # Filtering/predicting of data according to the model
    ################################################################################################

    seed = aPMM_Filter_1D.Simul.generateNewSeed()
    PMM_PMM_mseFilter, PMM_PMM_tabMSEInstantFilter = \
        Experiment(aPMM_Filter_1D, aParam_PMM, aParam_PMM, nbsamples, -1, 0)

    # on reinit la clé avec la même valeur
    aPMM_Filter_1D.Simul.setSeed(seed)
    PMM_HMM_mseFilter, PMM_HMM_tabMSEInstantFilter = \
        Experiment(aPMM_Filter_1D, aParam_PMM, aParam_HMM, nbsamples, -1, 0)

    return PMM_PMM_mseFilter, PMM_PMM_tabMSEInstantFilter, \
           PMM_HMM_mseFilter, PMM_HMM_tabMSEInstantFilter


if __name__ == '__main__':
    
    """
    python prg/PMM_Filter1D.py --nbsamples 80 --verbose 2 --plot
    python prg/PMM_Filter1D.py --nbsamples 80 --verbose 0 --nbExp 500
    """

    #-------------------------- PARSER d'OPTIONS -----------------------#
    parser = argparse.ArgumentParser(description='Filtering PMM data - 1D, mean 0, var 1.')
    addParseToParser(parser, ['repobase', 'nbsamples', 'with2sigma', 'nbExp'])
    args   = parser.parse_args()

    racine    = ''
    repobase  = args.repobase
    nbsamples = args.nbsamples
    with2sigma      = args.with2sigma
    nbExp     = args.nbExp
    plot      = args.plot
    verbose   = args.verbose
    if verbose>1: print('args=', args)

    if nbExp>3: 
        verbose = 0
        plot    = False

    print('nbsamples =', nbsamples)
    print('nbExp     =', nbExp)
    print('verbose   =', verbose)

    #--------------------------- ALGORITHM ----------------------#

    # Modele PMM et HMM par numéro et par exemple
    # iParamPMM = Generator_Param_PMM(paramsetnumber=0) 
    # iParamPMM = Generator_Param_PMM(param=(0.8, 0.6, 0.2, 0.0, 0.6)) # 46168523.88600336, 16620686.241700096, 3, (0.8, 0.6, 0.2, 0.0, 0.6), False, (0.8, 0.6, 0.2880, 0.4800, 0.4800)
    # iParamPMM = Generator_Param_PMM(param=(0.8, 0.4, 0.2, 0.8, 0.8)) # 550.3757273632257, 247.84582999702116, -1, (0.8, 0.4, 0.2, 0.8, 0.8), False, (0.8, 0.4, 0.128 0.32, 0.32)
    # iParamPMM = Generator_Param_PMM(param=(0.8, 0.4, 0.128, 0.32, 0.32)) # 550.3757273632257, 247.84582999702116, -1, (0.8, 0.4, 0.2, 0.8, 0.8), False, (0.8, 0.4, 0.128, 0.32, 0.32)
    iParamPMM = Generator_Param_PMM(param=(0.8, 0.4, 0.50, 0.10, 0.67)) 

    geniParamPMM  = iParamPMM.getnextparams()
    aParam_PMM    = next(geniParamPMM)
    strparamValue = aParam_PMM.get_abcde_Str()
    if aParam_PMM.is_GammaOK()==False:
        print('PMM Predict Unacceptable model! --> EXIT')
        exit(1)
    if verbose>1:
        # print('HMM ? ', aParam_PMM.is_MatCov_HMM())
        print(aParam_PMM.get_Gamma())

    a, b, c, d, e = aParam_PMM.get_abcde()
    iParamHMM    = Generator_Param_PMM(param=(a, b, a*b*b, a*b, a*b))
    geniParamHMM = iParamHMM.getnextparams()
    aParam_HMM   = next(geniParamHMM)
    if aParam_HMM.is_GammaOK()==False:
        print('HMM Predict Unacceptable model! --> EXIT')
        exit(1)
    if verbose>1:
        # print('HMM ? ', aParam_HMM.is_MatCov_HMM())
        print(aParam_HMM.get_Gamma())

    # tableaux pour les stats et les plot
    PMM_PMM_tabMSEInstantFilter = np.zeros(shape=(nbExp, nbsamples))
    PMM_HMM_tabMSEInstantFilter = np.zeros(shape=(nbExp, nbsamples))
    list_PMM_PMM_mseFilter = []
    list_PMM_HMM_mseFilter = []

    # Objet réunissant tous les calculs sur un PMM 1D de moyenne 0 et variance 1
    aPMM_Filter_1D = PMM_Filter_1D()

    with tqdm(total=nbExp) as pbar:
        with concurrent.futures.ProcessPoolExecutor() as executor:
            
            future_to_exp = {executor.submit(oneExperiment, aPMM_Filter_1D, aParam_PMM, aParam_HMM, nbsamples) : numExp for numExp in range(nbExp)}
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

    if nbExp>1:

        data_dir  = os.path.normpath(os.path.join(racine, repobase))
        plot_dir  = rf.set_dir(data_dir, 'Plot')
        numpy_dir = rf.set_dir(data_dir, 'Numpy')

        aPlot = Plots(plot, plot_dir, strparamValue, with2sigma=with2sigma, nbExp=nbExp)
        
        PMM_PMM_tabMeanMSEInstantFilter = np.mean(PMM_PMM_tabMSEInstantFilter, axis=0)
        PMM_HMM_tabMeanMSEInstantFilter = np.mean(PMM_HMM_tabMSEInstantFilter, axis=0)
        PMM_PMM_tabStdMSEInstantFilter  = np.std( PMM_PMM_tabMSEInstantFilter, axis=0)
        PMM_HMM_tabStdMSEInstantFilter  = np.std( PMM_HMM_tabMSEInstantFilter, axis=0)
        diffNum_PMM_HMM_Filter          = PMM_HMM_tabMeanMSEInstantFilter-PMM_PMM_tabMeanMSEInstantFilter
        diffnormNum_PMM_HMM_Filter      = diffNum_PMM_HMM_Filter/PMM_PMM_tabMeanMSEInstantFilter
        
        # plot instantaneous Mean MSE for filtering
        aPlot.PlotInstant_NumMSE('NumInstantMeanMSE_Filter', PMM_PMM_tabMeanMSEInstantFilter, PMM_PMM_tabStdMSEInstantFilter, PMM_HMM_tabMeanMSEInstantFilter, PMM_HMM_tabStdMSEInstantFilter)
        aPlot.PlotInstantDiff_NumMSE('NumInstantDiffMSE_Filter', diffNum_PMM_HMM_Filter)
        
        # Sauvegarde dans un fichier
        filename = os.path.join(numpy_dir, 'NumInstantDiffMSE_Filter'+f'_{nbsamples}_{nbExp}.npy')
        with open(filename, 'wb') as f:
            np.savez(f, PMM_PMM_tabMeanMSEInstantFilter=PMM_PMM_tabMeanMSEInstantFilter, \
                        PMM_HMM_tabMeanMSEInstantFilter=PMM_HMM_tabMeanMSEInstantFilter, \
                        diffNum_PMM_HMM_Filter         =diffNum_PMM_HMM_Filter, \
                        diffnormNum_PMM_HMM_Filter     =diffnormNum_PMM_HMM_Filter)

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import typing
import argparse

from tqdm import tqdm
import concurrent.futures

import numpy  as np

import pprint
pp = pprint.PrettyPrinter()

import tools.read_file  as    rf
from   settings.parser  import *
from   tools.plot       import Plots
from   tools.Param_PMM  import Param_PMM, Generator_Param_PMM
from   PMM_Filter1D     import PMM_Filter_1D

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning) 


class PMM_Predict_1D:

    def __init__(self) -> None:

        # Objet réunissant tous les calculs de filtrage sur un PMM 1D de moyenne 0 et variance 1
        self.aPMM_Filter_1D = PMM_Filter_1D()

    # generateur pour la variance
    def VARpredictg(self, N, paramPredict, Spredictnp1): # Equation 19 du papier MCAI
        A   = paramPredict.get_A() 
        BBt = paramPredict.get_BBt()
        S   = Spredictnp1
        for i in range(0, N):
            S = np.dot(A, np.dot(S, A.T)) + BBt
            yield S[0, 0]

    def predictg(self, paramSimul:Param_PMM, paramFilter:Param_PMM, paramPredict:Param_PMM, nbsamples:int, indStartPredict:int, verbose:int=0) \
                        -> tuple[float, float, float, float] :

        # on filtre jusqu'à l'indice indStartPredict
        generatorFilter = self.aPMM_Filter_1D.filterg(paramSimul, paramFilter, nbsamples)
        for i in range(0, min(nbsamples, indStartPredict+1)):
            xnp1, ynp1, Efilternp1, VARfilternp1, _ = next(generatorFilter)
            yield  xnp1, ynp1, Efilternp1, VARfilternp1

        # puis on prédit
        if indStartPredict+1 < nbsamples:
            generatorA = paramPredict.powerAg(nbsamples-(indStartPredict+1))
            
            # on conserve la trace du dernier filtré
            y_indStartPredict       = ynp1
            Efilter_indStartPredict = Efilternp1

            # le premier prédit
            Ak = next(generatorA)
            Epredictnp1   = Ak[0, 0] * Efilter_indStartPredict + Ak[0, 1] * y_indStartPredict # on implémente les formules du papier (réécrites dans le rapport)
            xnp1, ynp1, _, _, S = next(generatorFilter)
            yield  xnp1, ynp1, Epredictnp1, S[0, 0]

            # ensuite on filtre et on prédit simultanément
            generatorVARpredict = self.VARpredictg(nbsamples-(indStartPredict+1)-1, paramPredict, S)
            for i in range(indStartPredict+2, nbsamples):
                Ak = next(generatorA)
                Epredictnp1   = Ak[0, 0] * Efilter_indStartPredict + Ak[0, 1] * y_indStartPredict # on implémente les formules du papier (réécrites dans le rapport)
                VARpredictnp1 = next(generatorVARpredict)
                xnp1, ynp1, _, _, _ = next(generatorFilter)
                yield  xnp1, ynp1, Epredictnp1, VARpredictnp1


def Experiment(aPMM_Predict_1D:PMM_Predict_1D, paramSimul:Param_PMM, paramFilter:Param_PMM, paramPredict:Param_PMM, \
                    nbsamples:int, indStartPredict:int, numExp:int, aPlot:Plots, verbose:int=0) -> tuple[float, float]:
    
    strSimul   = 'PMM'
    if paramSimul.is_MatCov_HMM():   strSimul   = 'HMM'
    strFilter  = 'PMM'
    if paramFilter.is_MatCov_HMM():  strFilter  = 'HMM'
    strPredict = 'PMM'
    if paramPredict.is_MatCov_HMM(): strPredict = 'HMM'

    # Simulation, filtering and prediction of data according to the model
    generatorPrediction = aPMM_Predict_1D.predictg(paramSimul, paramFilter, paramPredict, nbsamples, indStartPredict, verbose)
    tabFilterPredict    = np.array([list(ele) for ele in list(generatorPrediction)])
    msePredict = 0.
    if len(tabFilterPredict[indStartPredict+1:, 2])>0:
        msePredict = (np.square(tabFilterPredict[indStartPredict+1:, 2]-tabFilterPredict[indStartPredict+1:, 0])).mean() # on ne calcule l'erreur de prédiction que sur la partie prédite

    if verbose == 2:
        print('tabFilterPredict=', tabFilterPredict)
        print('len tabFilterPredict=', np.shape(tabFilterPredict))
        mseFilter = (np.square(tabFilterPredict[0:min(indStartPredict+1,nbsamples), 2]-tabFilterPredict[0:min(indStartPredict+1,nbsamples), 0])).mean() # on ne calcule l'erreur de prédiction que sur la partie prédite
        print('mseFilter=', mseFilter)

    # Dessin si requis
    titleFigure   = strSimul+' simulation ; '+strFilter+' filtering ; '+strPredict+' prediction'
    filename      = 'Simul'+strSimul+'_Filter'+strFilter+'_Predict'+strPredict+f'_{nbsamples}_{indStartPredict}_'+str(numExp)+'.png'
    aPlot.PlotX(filename, titleFigure, tabFilterPredict, None, msePredict)

    return msePredict, np.square(tabFilterPredict[:, 2]-tabFilterPredict[:, 0])

def oneExperiment(aPMM_Predict_1D, aParam_PMM, aParam_HMM, nbsamples, indStartPredict, numExp, aPlot):
    
    ################################################################################################
    # Filtering/predicting of data according to the model
    ################################################################################################

    # On commence par le HMM
    # print('HMM, HMM, HMM, HMM, HMM, HMM, HMM, HMM, HMM, ')
    seed = aPMM_Predict_1D.aPMM_Filter_1D.aPMM_Simul_1D.generateNewSeed()
    PMM_HMM_msePredict, PMM_HMM_tabMSEInstantPredict = \
            Experiment(aPMM_Predict_1D, aParam_PMM, aParam_HMM, aParam_HMM, nbsamples, indStartPredict, numExp, aPlot, verbose=0)

    # On poursuit avec le PMM
    # print('PMM, PMM, PMM, PMM, PMM, PMM, PMM, PMM, PMM, ')
    aPMM_Predict_1D.aPMM_Filter_1D.aPMM_Simul_1D.setSeed(seed)
    PMM_PMM_msePredict, PMM_PMM_tabMSEInstantPredict = \
            Experiment(aPMM_Predict_1D, aParam_PMM, aParam_PMM, aParam_PMM, nbsamples, indStartPredict, numExp, aPlot, verbose=0)

    return PMM_PMM_msePredict, PMM_PMM_tabMSEInstantPredict, PMM_HMM_msePredict, PMM_HMM_tabMSEInstantPredict


if __name__ == '__main__':
    
    """
    python prg/PMM_Predict1D.py --nbsamples 80 --indStartPredict 40 --verbose 2 --nbExp 1 --plot --with2sigma
    python prg/PMM_Predict1D.py --nbsamples 80 --indStartPredict 40 --verbose 0 --nbExp 500
    """
    #-------------------------- PARSER d'OPTIONS -----------------------#
    parser = argparse.ArgumentParser(description='Predicting PMM data - 1D, mean 0, var 1.')
    addParseToParser(parser, ['repobase', 'nbsamples', 'indStartPredict', 'with2sigma', 'nbExp'])
    args   = parser.parse_args()

    racine          = ''
    repobase        = args.repobase
    nbsamples       = args.nbsamples
    indStartPredict = args.indStartPredict
    plot            = args.plot
    with2sigma      = args.with2sigma
    nbExp           = args.nbExp
    verbose         = args.verbose
    if verbose>1: print('args=', args)

    if nbExp>3: 
        verbose = 0
        plot    = False
    if nbsamples<1:
        print("The number of samples should be at least 1! --> EXIT")
        exit(1)
    if nbsamples==1: # pas de dessin possible
        plot = False
    if indStartPredict<0:
        print("The index for starting prediction must be >= 0! --> EXIT")
        exit(1)

    # print('nbsamples       =', nbsamples)
    # print('indStartPredict =', indStartPredict)
    # print('nbExp           =', nbExp)
    # print('verbose         =', verbose)

    #--------------------------- ALGORITHM ----------------------#

    # ListeTupleToConsider = [(0.8, 0.6, 0.2, 0.0, 0.6)] # 46168523.88600336, 16620686.241700096, 3, (0.8, 0.6, 0.2, 0.0, 0.6), False, (0.8, 0.6, 0.288, 0.480, 0.480)
    # ListeTupleToConsider = [(0.8, 0.4, 0.2, 0.8, 0.8)] # 550.3757273632257, 247.84582999702116, -1, (0.8, 0.4, 0.2, 0.8, 0.8), False, (0.8, 0.4, 0.128 0.32, 0.32)
    # ListeTupleToConsider = [(0.8, 0.4, 0.128, 0.32, 0.32)] # 550.3757273632257, 247.84582999702116, -1, (0.8, 0.4, 0.2, 0.8, 0.8), False, (0.8, 0.4, 0.128, 0.32, 0.32)
    # ListeTupleToConsider = [(0.8, 0.4, 0.2, 0.8, 0.8)] # 550.3757273632257, 247.84582999702116, -1, (0.8, 0.4, 0.2, 0.8, 0.8), False, (0.8, 0.4, 0.128, 0.32, 0.32)
    a, b = 0.9, -0.2
    ListeTupleToConsider = [(a, b, a*b*b, a*b, a*b-0.4)]
    
    listParamPMMHMM = []
    for tupleparam in list(ListeTupleToConsider):
        aParam_PMM = Param_PMM(*(tupleparam))
        a, b       = tupleparam[0], tupleparam[1]
        aParam_HMM = Param_PMM(a, b, a*b*b, a*b, a*b)
        if aParam_PMM.is_GammaOK() and aParam_HMM.is_GammaOK():
            listParamPMMHMM.append((aParam_PMM, aParam_HMM))
    
    strparamPMM = ''
    if len(list(listParamPMMHMM)) == 0:
        print('Aucun tuple à considérer ! --> EXIT')
        exit(1)
    elif len(list(listParamPMMHMM)) == 1:
        strparamPMM = listParamPMMHMM[0][0].get_abcde_Str()
        
    # For plots
    data_dir = os.path.normpath(os.path.join(racine, repobase))
    plot_dir = rf.set_dir(data_dir, 'Plot')
    aPlot    = Plots(plot, plot_dir, strparamPMM, indStartPredict, with2sigma=with2sigma, nbExp=nbExp)
 
    # tableaux pour les stats et les plot
    PMM_PMM_tabMSEInstantFilterPredict = np.zeros(shape=(nbExp, nbsamples))
    PMM_HMM_tabMSEInstantFilterPredict = np.zeros(shape=(nbExp, nbsamples))
    list_PMM_PMM_msePredict = []
    list_PMM_HMM_msePredict = []

    # Objet réunissant tous les calculs sur un PMM 1D de moyenne 0 et variance 1
    aPMM_Predict_1D = PMM_Predict_1D()

    # pool = concurrent.futures.ProcessPoolExecutor()
    # actual_cpu_count = os.cpu_count()
    # print('pool._max_workers=', pool._max_workers)
    # print('actual_cpu_count =', actual_cpu_count)

    # Loop on experiments for mean results
    with tqdm(total=nbExp) as pbar:
        with concurrent.futures.ProcessPoolExecutor() as executor:
            future_to_exp = {executor.submit(oneExperiment, aPMM_Predict_1D, *listParamPMMHMM[0], nbsamples, indStartPredict, numExp, aPlot) : numExp for numExp in range(nbExp)}
            for future in concurrent.futures.as_completed(future_to_exp):
                numExp = future_to_exp[future]
                try:
                    tupleResult = future.result()
                    pbar.update(1)
                except Exception as exc:
                    print('Exp %r generated an exception: %s' % (numExp, exc))
                else:
                    list_PMM_PMM_msePredict.append(tupleResult[0])
                    PMM_PMM_tabMSEInstantFilterPredict[numExp, :] = tupleResult[1]
                    list_PMM_HMM_msePredict.append(tupleResult[2])
                    PMM_HMM_tabMSEInstantFilterPredict[numExp, :] = tupleResult[3]

    if indStartPredict+1<nbsamples:
        print('mean PMM_PMM_msePredict = ', round(np.mean(list_PMM_PMM_msePredict), 3))
        print('mean PMM_HMM_msePredict = ', round(np.mean(list_PMM_HMM_msePredict), 3))


    # dessin des moyennes
    if nbsamples>1: # pas de dessin possible
        aPlot.plot = True
    numpy_dir  = rf.set_dir(data_dir, 'Numpy')

    PMM_PMM_tabMeanMSEInstantFilterPredict = np.mean(PMM_PMM_tabMSEInstantFilterPredict, axis=0)
    PMM_HMM_tabMeanMSEInstantFilterPredict = np.mean(PMM_HMM_tabMSEInstantFilterPredict, axis=0)
    PMM_PMM_tabStdMSEInstantFilterPredict  = np.std( PMM_PMM_tabMSEInstantFilterPredict, axis=0)
    PMM_HMM_tabStdMSEInstantFilterPredict  = np.std( PMM_HMM_tabMSEInstantFilterPredict, axis=0)
    diffNum_PMM_HMM_FilterPredict     = PMM_HMM_tabMeanMSEInstantFilterPredict-PMM_PMM_tabMeanMSEInstantFilterPredict
    diffnormNum_PMM_HMM_FilterPredict = diffNum_PMM_HMM_FilterPredict/PMM_PMM_tabMeanMSEInstantFilterPredict
    
    # plot instantaneous Mean MSE for prediction
    aPlot.PlotInstant_NumMSE(    'NumInstantMeanMSE_FilterPredict', PMM_PMM_tabMeanMSEInstantFilterPredict, PMM_PMM_tabStdMSEInstantFilterPredict, PMM_HMM_tabMeanMSEInstantFilterPredict, PMM_HMM_tabStdMSEInstantFilterPredict)
    aPlot.PlotInstantDiff_NumMSE('NumInstantDiffMSE_FilterPredict', diffNum_PMM_HMM_FilterPredict)
    
    # Sauvegarde dans un fichier
    filename = os.path.join(numpy_dir, 'NumInstantDiffMSE_FilterPredict'+f'_{nbsamples}_{indStartPredict}_{nbExp}.npy')
    with open(filename, 'wb') as f:
        np.savez(f, PMM_PMM_tabMeanMSEInstantFilterPredict=PMM_PMM_tabMeanMSEInstantFilterPredict, \
                    PMM_PMM_tabStdMSEInstantFilterPredict =PMM_PMM_tabStdMSEInstantFilterPredict, \
                    PMM_HMM_tabMeanMSEInstantFilterPredict=PMM_HMM_tabMeanMSEInstantFilterPredict, \
                    PMM_HMM_tabStdMSEInstantFilterPredict =PMM_HMM_tabStdMSEInstantFilterPredict, \
                    diffNum_PMM_HMM_FilterPredict         =diffNum_PMM_HMM_FilterPredict, \
                    diffnormNum_PMM_HMM_FilterPredict     =diffnormNum_PMM_HMM_FilterPredict)

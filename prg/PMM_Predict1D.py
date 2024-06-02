#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import typing
import argparse
import math

from tqdm import tqdm
import concurrent.futures

import numpy  as np

import pprint
pp = pprint.PrettyPrinter()

import tools.read_file  as    rf
from   settings.parser  import *
from   tools.plot       import Plots
from   tools.Param_PMM  import Param_PMM, checkTh_PMM_HMM, check_CovMatrix
from   PMM_Filter1D     import PMM_Filter_1D

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning) 

def checkNum_PMM_HMM(aParam_PMM, aParam_HMM):
    try:
        oneExperiment(aParam_PMM, aParam_HMM, nbsamples=5, indStartPredict=2)
    except Exception as exc:
        print(f'Model {aParam_PMM.get_abcde_Str_noround()} generated an exception (numeric)')
        return False
    return True

class PMM_Predict_1D:

    def __init__(self) -> None:
        self.__aPMM_Filter_1D = PMM_Filter_1D()

    def generateNewSeed(self):
        return self.__aPMM_Filter_1D.generateNewSeed()

    def setSeed(self, Key):
        self.__aPMM_Filter_1D.setSeed(Key)

    # generateur pour la variance de prédiction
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
        generatorFilter = self.__aPMM_Filter_1D.filterg(paramSimul, paramFilter, nbsamples)
        for i in range(0, min(nbsamples, indStartPredict+1)):
            xnp1, ynp1, Efilternp1, VARfilternp1, _ = next(generatorFilter)
            # if isinstance(Efilternp1, complex):
            #     print('Efilternp1=', Efilternp1)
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
            # if isinstance(Epredictnp1, complex):
            #     print('A Epredictnp1=', Epredictnp1)
            xnp1, ynp1, _, _, S = next(generatorFilter)
            yield  xnp1, ynp1, Epredictnp1, S[0, 0]

            # ensuite on filtre et on prédit simultanément
            generatorVARpredict = self.VARpredictg(nbsamples-(indStartPredict+1)-1, paramPredict, S)
            for i in range(indStartPredict+2, nbsamples):
                Ak = next(generatorA)
                Epredictnp1   = Ak[0, 0] * Efilter_indStartPredict + Ak[0, 1] * y_indStartPredict # on implémente les formules du papier (réécrites dans le rapport)
                # if isinstance(Epredictnp1, complex):
                #     print('B Epredictnp1=', Epredictnp1)
                VARpredictnp1 = next(generatorVARpredict)
                xnp1, ynp1, _, _, _ = next(generatorFilter)
                yield  xnp1, ynp1, Epredictnp1, VARpredictnp1


def Experiment(aPMM_Predict_1D:PMM_Predict_1D, paramSimul:Param_PMM, paramFilter:Param_PMM, paramPredict:Param_PMM, \
                    nbsamples:int, indStartPredict:int, numExp:int, aPlot:Plots=None, verbose:int=0) -> tuple[float, float]:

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
    if aPlot != None:
        strSimul   = 'PMM'
        if paramSimul.is_MatCov_HMM():   strSimul   = 'HMM'
        strFilter  = 'PMM'
        if paramFilter.is_MatCov_HMM():  strFilter  = 'HMM'
        strPredict = 'PMM'
        if paramPredict.is_MatCov_HMM(): strPredict = 'HMM'
        titleFigure = strSimul+' simulation ; '+strFilter+' filtering ; '+strPredict+' prediction'
        filename    = 'Simul'+strSimul+'_Filter'+strFilter+'_Predict'+strPredict+f'_{nbsamples}_{indStartPredict}_'+str(numExp)+'.png'
        # if isinstance(msePredict, complex):
        #     print('msePredict=', msePredict)
        #     print('tabFilterPredict=', tabFilterPredict)
        aPlot.PlotX(filename, titleFigure, tabFilterPredict, None, msePredict)

    return msePredict, np.square(tabFilterPredict[:, 2]-tabFilterPredict[:, 0])

def oneExperiment(aParam_PMM, aParam_HMM, nbsamples, indStartPredict, numExp=-1, aPlot=None):

    # print(aParam_PMM, aParam_HMM)
    # print(aParam_PMM.is_MatCov_HMM(), aParam_HMM.is_MatCov_HMM())
    
    # Objet réunissant tous les calculs sur un PMM 1D de moyenne 0 et variance 1
    aPMM_Predict_1D = PMM_Predict_1D()

    ###########################################################################
    # Filtering/predicting of data according to the model
    ###########################################################################

    # print('HMM, HMM, HMM, HMM, HMM, HMM, HMM, HMM, HMM, ')
    seed = aPMM_Predict_1D.generateNewSeed()
    HMM_msePredict, HMM_tabMSEInstantPredict = \
            Experiment(aPMM_Predict_1D, aParam_PMM, aParam_HMM, aParam_HMM, nbsamples, indStartPredict, numExp, aPlot, verbose=0)

    # print('PMM, PMM, PMM, PMM, PMM, PMM, PMM, PMM, PMM, ')
    aPMM_Predict_1D.setSeed(seed)
    PMM_msePredict, PMM_tabMSEInstantPredict = \
            Experiment(aPMM_Predict_1D, aParam_PMM, aParam_PMM, aParam_PMM, nbsamples, indStartPredict, numExp, aPlot, verbose=0)
    
    # print('PMM_msePredict=', PMM_msePredict)
    # print('HMM_msePredict=', HMM_msePredict)
    return PMM_msePredict, PMM_tabMSEInstantPredict, HMM_msePredict, HMM_tabMSEInstantPredict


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
    # print('verbose         =', verbose

    #--------------------------- ALGORITHM ----------------------#

    # HMM avec un valeur propre à 0 dans BBt
    # b = 0.25
    # a = math.sqrt(1./(1-b*b))
    # print('a, b=', a, b)
    # ListeTupleToConsider = [(a, b, a*b*b, a*b, a*b)]
    # a, b = 0.9, -0.2
    # ListeTupleToConsider = [(a, b, a*b*b, a*b-0.2, a*b-0.4)]
    # ListeTupleToConsider = [(a, b, a*b*b, a*b, a*b-0.4)]
    # ListeTupleToConsider = [(0.6, 0.2, 0.0, 0.8, 0.8)] #11.613509023181257, -1, (0.6, 0.2, 0.0, 0.8, 0.8), False, (0.6000000000000001, 0.2, 0.024000000000000007, 0.12000000000000002, 0.12000000000000002)
    # ListeTupleToConsider = [(0.6000000000000001, 0.4, 0.0, 0.2, 0.2)] #0.02017793627272023, 0.0017366176515231477, 0, (0.6000000000000001, 0.4, 0.0, 0.2, 0.2), False, (0.6000000000000001, 0.4, 0.09600000000000003, 0.24000000000000005, 0.24000000000000005)
    # ListeTupleToConsider = [(0.8181818181818182, 0.36363636363636365, 0.2727272727272727, 0.7272727272727273, 0.7272727272727273)] #12.013671997831946, 28.561373179964043, -1, (0.8181818181818182, 0.36363636363636365, 0.2727272727272727, 0.7272727272727273, 0.7272727272727273), False, (0.8181818181818182, 0.36363636363636365, 0.1081893313298272, 0.2975206611570248, 0.2975206611570248)
    # ListeTupleToConsider = [(0.6, 0.2, 0.1, 0.1, 0.9)] # modele avec MSE filter qui tend vers 0
    # ListeTupleToConsider = [(2/3, 0.0, 2/3, 1/3, 1/3)]
    # ListeTupleToConsider = [(0.8, 0.6000000000000001, 0.2, 0.2, 0.8)]
    # ListeTupleToConsider = [(0.5454545454545454, 0.18181818181818182, 0.0, 0.7272727272727273, 0.9090909090909092)] # modele avec MSE filter qui tend vers 0
    # ListeTupleToConsider = [(0.6 , 0.2 , 0.1 , 0.1 , 0.9)]  # modele avec MSE filter qui tend vers 0
    # ListeTupleToConsider = [(0.8, 0.2, 0.2, 0.6, 0.4)] 
    # ListeTupleToConsider = [(0.5454545454545454, 0.2727272727272727, 0.09090909090909091, 0.9090909090909092, 0.9090909090909092)] # Modele avec MSE predicting qui tend lentement vers 1
    # ListeTupleToConsider = [(0.5454545454545454, 0.36363636363636365, 0.5454545454545454, 0.8181818181818182, 0.8181818181818182)] # Modele avec MSE predicting qui ne tend pas vers 1
    #ListeTupleToConsider = [(0.6, 0.2, 0.8, 0.2, 0.4)] # Modele avec Pic dans PMM et dans HMM
    # ListeTupleToConsider = [(0.30000000000000004, 0.30000000000000004, 0.8, 0.0, 0.)]
    ListeTupleToConsider = [(0.5454545454545454, 0.2727272727272727, 0.09090909090909091, 0.9090909090909092, 0.9090909090909092)]
    # ListeTupleToConsider = [(0.5454545454545454, 0.2727272727272727, 0.04057099924868519, 0.14876033057851237, 0.14876033057851237)] # C'est le HMM du précédent!
    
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
        
    # For plots
    data_dir = os.path.normpath(os.path.join(racine, repobase))
    plot_dir = rf.set_dir(data_dir, 'Plot')
    aPlot    = Plots(plot, plot_dir, strparamPMM, indStartPredict, with2sigma=with2sigma, nbExp=nbExp)
 
    # tableaux pour les stats et les plot
    PMM_tabMSEInstantFilterPredict = np.zeros(shape=(nbExp, nbsamples))
    HMM_tabMSEInstantFilterPredict = np.zeros(shape=(nbExp, nbsamples))
    list_PMM_msePredict = []
    list_HMM_msePredict = []

    pool = concurrent.futures.ProcessPoolExecutor()
    n_workers = pool._max_workers
    # actual_cpu_count = os.cpu_count()
    # print('pool._max_workers=', pool._max_workers)
    # print('actual_cpu_count =', actual_cpu_count)

    # Loop on experiments for mean results
    ListeTuplePB = []
    with tqdm(total=nbExp) as pbar:
        with concurrent.futures.ProcessPoolExecutor() as executor:
            future_to_exp = {executor.submit(oneExperiment, *listParamPMMHMM[0], nbsamples, indStartPredict, numExp, aPlot) : numExp for numExp in range(nbExp)}
            for future in concurrent.futures.as_completed(future_to_exp):
                numExp = future_to_exp[future]
                try:
                    tupleResult = future.result()
                    pbar.update(1)
                except Exception as exc:
                    print('Exp %r generated an exception: %s' % (numExp, exc))
                    print(f'Model {listParamPMMHMM[0]} generated an exception (theoric)')
                else:
                    # print('tupleResult=', tupleResult)
                    list_PMM_msePredict.append(tupleResult[0])
                    PMM_tabMSEInstantFilterPredict[numExp, :] = tupleResult[1]
                    list_HMM_msePredict.append(tupleResult[2])
                    HMM_tabMSEInstantFilterPredict[numExp, :] = tupleResult[3]

    if len(list_PMM_msePredict)>1:
        if indStartPredict+1<nbsamples:
            print('mean PMM_PMM_msePredict = ', round(np.mean(list_PMM_msePredict), 3))
            print('mean PMM_HMM_msePredict = ', round(np.mean(list_HMM_msePredict), 3))

        # dessin des moyennes
        if nbsamples>1: # pas de dessin possible
            aPlot.plot = True
        numpy_dir  = rf.set_dir(data_dir, 'Numpy')

        PMM_tabMeanMSEInstantFilterPredict = np.mean(PMM_tabMSEInstantFilterPredict, axis=0)
        HMM_tabMeanMSEInstantFilterPredict = np.mean(HMM_tabMSEInstantFilterPredict, axis=0)
        PMM_tabStdMSEInstantFilterPredict  = np.std( PMM_tabMSEInstantFilterPredict, axis=0)
        HMM_tabStdMSEInstantFilterPredict  = np.std( HMM_tabMSEInstantFilterPredict, axis=0)
        diffNum_PMM_HMM_FilterPredict      = HMM_tabMeanMSEInstantFilterPredict-PMM_tabMeanMSEInstantFilterPredict
        diffnormNum_PMM_HMM_FilterPredict  = diffNum_PMM_HMM_FilterPredict/PMM_tabMeanMSEInstantFilterPredict
        
        # plot instantaneous Mean MSE for prediction
        aPlot.PlotInstant_NumMSE(    'NumInstantMeanMSE_FilterPredict', PMM_tabMeanMSEInstantFilterPredict, PMM_tabStdMSEInstantFilterPredict, HMM_tabMeanMSEInstantFilterPredict, HMM_tabStdMSEInstantFilterPredict)
        aPlot.PlotInstantDiff_NumMSE('NumInstantDiffMSE_FilterPredict', diffNum_PMM_HMM_FilterPredict)
        
        # Sauvegarde dans un fichier
        filename = os.path.join(numpy_dir, 'NumInstantDiffMSE_FilterPredict'+f'_{nbsamples}_{indStartPredict}_{nbExp}.npy')
        with open(filename, 'wb') as f:
            np.savez(f, PMM_tabMeanMSEInstantFilterPredict = PMM_tabMeanMSEInstantFilterPredict, \
                        PMM_tabStdMSEInstantFilterPredict  = PMM_tabStdMSEInstantFilterPredict, \
                        HMM_tabMeanMSEInstantFilterPredict = HMM_tabMeanMSEInstantFilterPredict, \
                        HMM_tabStdMSEInstantFilterPredict  = HMM_tabStdMSEInstantFilterPredict, \
                        diffNum_PMM_HMM_FilterPredict      =diffNum_PMM_HMM_FilterPredict, \
                        diffnormNum_PMM_HMM_FilterPredict  =diffnormNum_PMM_HMM_FilterPredict)

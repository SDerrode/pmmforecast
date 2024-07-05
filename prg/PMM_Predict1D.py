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

    def __init__(self, paramSimul, paramFilter, paramPredict, nbsamples, indStartPredict) -> None:
        self.paramPredict     = paramPredict
        self.paramFilter      = paramFilter
        self.paramSimul       = paramSimul
        self.nbsamples        = nbsamples
        self.indStartPredict  = indStartPredict
        self.__aPMM_Filter_1D = PMM_Filter_1D(paramSimul, paramFilter, nbsamples)

    def generateNewSeed(self):
        return self.__aPMM_Filter_1D.generateNewSeed()

    def setSeed(self, Key):
        self.__aPMM_Filter_1D.setSeed(Key)

    # generateur pour la variance de prédiction
    def VARpredictg(self, N, Snp1predictnp1): # Equation 19 du papier MCAI
        A    = self.paramPredict.get_A() 
        BBt  = self.paramPredict.get_BBt()
        Snp1 = Snp1predictnp1
        for i in range(0, N):
            Snp1 = np.dot(A, np.dot(Snp1, A.T)) + BBt
            yield Snp1

    def predictg(self, verbose:int=0) :

        # on filtre jusqu'à l'indice indStartPredict
        generatorFilter = self.__aPMM_Filter_1D.filterg()
        for i in range(0, min(self.nbsamples, self.indStartPredict+1)):
            xnp1, ynp1, Efilternp1, VARfilternp1, _ = next(generatorFilter)
            # if isinstance(Efilternp1, complex):
            #     print('Efilternp1=', Efilternp1)
            yield  xnp1, ynp1, Efilternp1, VARfilternp1, np.nan, np.nan

        # puis on prédit
        if self.indStartPredict+1 < self.nbsamples:
            generatorA = self.paramPredict.powerAg(self.nbsamples-(self.indStartPredict+1))
            
            # on conserve la trace du dernier filtré
            y_indStartPredict       = ynp1
            Efilter_indStartPredict = Efilternp1

            # le premier prédit
            Ak = next(generatorA)
            Epredictnp1   = Ak[0, 0] * Efilter_indStartPredict + Ak[0, 1] * y_indStartPredict # on implémente les formules du papier (réécrites dans le rapport)
            # if isinstance(Epredictnp1, complex):
            #     print('A Epredictnp1=', Epredictnp1)
            xnp1, ynp1, _, _, S = next(generatorFilter)
            yield  xnp1, ynp1, Epredictnp1, S[0, 0], S[0, 1], S[1, 1]

            # ensuite on filtre et on prédit simultanément
            generatorVARpredict = self.VARpredictg(self.nbsamples-(self.indStartPredict+1)-1, S)
            for i in range(self.indStartPredict+2, self.nbsamples):
                Ak = next(generatorA)
                Epredictnp1   = Ak[0, 0] * Efilter_indStartPredict + Ak[0, 1] * y_indStartPredict # on implémente les formules du papier (réécrites dans le rapport)
                # if isinstance(Epredictnp1, complex):
                #     print('B Epredictnp1=', Epredictnp1)
                Snp1 = next(generatorVARpredict)
                xnp1, ynp1, _, _, _ = next(generatorFilter)
                yield  xnp1, ynp1, Epredictnp1, Snp1[0, 0], Snp1[0, 1], Snp1[1, 1]


    def Experiment(self, numExp:int, aPlot:Plots=None, verbose:int=0) -> tuple[float, float]:

        # Simulation, filtering and prediction of data according to the model
        generatorPrediction = self.predictg(verbose)
        tabFilterPredict    = np.array([list(ele) for ele in list(generatorPrediction)])
        msePredict = np.nan
        if len(tabFilterPredict[self.indStartPredict+1:, 2])>0:
            msePredict = (np.square(tabFilterPredict[self.indStartPredict+1:, 2]-tabFilterPredict[self.indStartPredict+1:, 0])).mean() # on ne calcule l'erreur de prédiction que sur la partie prédite

        if verbose == 2:
            print('tabFilterPredict=', tabFilterPredict)
            print('len tabFilterPredict=', np.shape(tabFilterPredict))
            mseFilter = (np.square(tabFilterPredict[0:min(self.indStartPredict+1, self.nbsamples), 2]-tabFilterPredict[0:min(self.indStartPredict+1, self.nbsamples), 0])).mean() # on ne calcule l'erreur de prédiction que sur la partie prédite
            print('mseFilter=', mseFilter)

        # Dessin si requis
        if aPlot != None:
            strSimul   = 'PMM'
            if self.paramSimul.is_MatCov_HMM():   strSimul   = 'HMM'
            strFilter  = 'PMM'
            if self.paramFilter.is_MatCov_HMM():  strFilter  = 'HMM'
            strPredict = 'PMM'
            if self.paramPredict.is_MatCov_HMM(): strPredict = 'HMM'
            titleFigure = strSimul+' simulation ; '+strFilter+' filtering ; '+strPredict+' prediction'
            filename    = 'Simul'+strSimul+'_Filter'+strFilter+'_Predict'+strPredict+f'_{self.nbsamples}_{self.indStartPredict}_'+str(numExp)+'.png'
            aPlot.PlotX(filename, titleFigure, tabFilterPredict, None, msePredict)

        MSE_X = np.square(tabFilterPredict[:, 2]-tabFilterPredict[:, 0])
        MSE_Y = np.square(tabFilterPredict[:, 4]-tabFilterPredict[:, 1])
        return msePredict, MSE_X, MSE_Y

def oneExperiment(aParam_PMM, aParam_HMM, nbsamples, indStartPredict, numExp=-1, aPlot=None):

    ###########################################################################
    # Filtering/predicting of data according to the model
    ###########################################################################

    # print('HMM, HMM, HMM, HMM, HMM, HMM, HMM, HMM, HMM, ')
    aPMM_Predict_HMM = PMM_Predict_1D(aParam_PMM, aParam_HMM, aParam_HMM, nbsamples, indStartPredict)
    seed = aPMM_Predict_HMM.generateNewSeed()
    HMM_msePredict, HMM_tabMSEInstantPredict_X, HMM_tabMSEInstantPredict_Y = aPMM_Predict_HMM.Experiment(numExp, aPlot, verbose=0)

    # print('PMM, PMM, PMM, PMM, PMM, PMM, PMM, PMM, PMM, ')
    aPMM_Predict_PMM = PMM_Predict_1D(aParam_PMM, aParam_PMM, aParam_PMM, nbsamples, indStartPredict)
    aPMM_Predict_PMM.setSeed(seed)
    PMM_msePredict, PMM_tabMSEInstantPredict_X, PMM_tabMSEInstantPredict_Y = aPMM_Predict_PMM.Experiment(numExp, aPlot, verbose=0)
    
    # print('PMM_msePredict=', PMM_msePredict)
    # print('HMM_msePredict=', HMM_msePredict)
    return PMM_msePredict, PMM_tabMSEInstantPredict_X, PMM_tabMSEInstantPredict_Y, HMM_msePredict, HMM_tabMSEInstantPredict_X, HMM_tabMSEInstantPredict_Y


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

    # a, b = 0.9, -0.2
    # ListeTupleToConsider = [(a, b, a*b*b, a*b, a*b)]
    # ListeTupleToConsider = [(a, b, a*b*b, a*b-0.2, a*b-0.4)]

    # Tous les modeles d'une grille 10 dont la MSE de filtrage converge vers 0. 
    # PREDICTION indique que la MSE de prediction ne tend pas vers 1
    ListeTupleToConsider = [(0.1, 0.9, 0.6000000000000001, 0.30000000000000004, 0.30000000000000004)] # PREDICTION
    # ListeTupleToConsider = [(0.5, 0.0, 0.5, 0.5, 0.5)]                                                # PREDICTION
    # ListeTupleToConsider = [(0.1, 0.8, 0.9, 0.5, 0.5)]                                                # PREDICTION
    # ListeTupleToConsider = [(0.9, 0.4, 0.9, 0.30000000000000004, 0.30000000000000004)]                # PREDICTION
    # ListeTupleToConsider = [(0.8, 0.5, 0.9, 0.7000000000000001, 0.1)]
    # ListeTupleToConsider = [(0.2, 0.5, 0.2, 0.9, 0.1)]
    # ListeTupleToConsider = [(0.30000000000000004, 0.5, 0.30000000000000004, 0.8, 0.8)]                # PREDICTION
    # ListeTupleToConsider = [(0.6000000000000001, 0.8, 0.9, 0.6000000000000001, 0.6000000000000001)]   # PREDICTION
    # ListeTupleToConsider = [(0.9, 0.8, 0.9, 0.9, 0.9)]                                                # PREDICTION
    # ListeTupleToConsider = [(0.30000000000000004, 0.9, 0.30000000000000004, 0.4, 0.4)]                # PREDICTION
    # ListeTupleToConsider = [(0.6000000000000001, 0.9, 0.9, 0.7000000000000001, 0.7000000000000001)]   # PREDICTION
    # ListeTupleToConsider = [(0.7000000000000001, 0.9, 0.7000000000000001, 0.6000000000000001, 0.9)]
    
    # 1 cas particullier
    # ListeTupleToConsider = [(0.8, 0.5, 0.9, 0.7000000000000001, 0.1)] # modele 5 de la table 2


    listParamPMMHMM = []
    for tupleparam in list(ListeTupleToConsider):
        aParam_PMM, aParam_HMM = checkTh_PMM_HMM(*(tupleparam))
        if aParam_PMM != None:
            listParamPMMHMM.append((aParam_PMM, aParam_HMM))
            
            # beta_1  = aParam_PMM.get_beta_1()
            # beta_2  = aParam_PMM.get_beta_2()
            # beta_3  = aParam_PMM.get_beta_3()
            # alpha_1 = aParam_PMM.get_alpha_1()
            # alpha_2 = aParam_PMM.get_alpha_2()
            # alpha_3 = aParam_PMM.get_alpha_3()
            # alpha_4 = aParam_PMM.get_alpha_4()
            # print('### det BBt = ', beta_2**2 - beta_1* beta_3)
            # print('A=', aParam_PMM.get_A())
            # print('alpha_1 =', aParam_PMM.get_alpha_1())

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
    PMM_tabMSEInstantFilterPredict_X = np.zeros(shape=(nbExp, nbsamples))
    PMM_tabMSEInstantFilterPredict_Y = np.zeros(shape=(nbExp, nbsamples))
    HMM_tabMSEInstantFilterPredict_X = np.zeros(shape=(nbExp, nbsamples))
    HMM_tabMSEInstantFilterPredict_Y = np.zeros(shape=(nbExp, nbsamples))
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
                    PMM_tabMSEInstantFilterPredict_X[numExp, :] = tupleResult[1]
                    PMM_tabMSEInstantFilterPredict_Y[numExp, :] = tupleResult[2]
                    list_HMM_msePredict.append(tupleResult[3])
                    HMM_tabMSEInstantFilterPredict_X[numExp, :] = tupleResult[4]
                    HMM_tabMSEInstantFilterPredict_Y[numExp, :] = tupleResult[5]

    if len(list_PMM_msePredict)>1:
        if indStartPredict+1<nbsamples:
            print('mean HMM_msePredict = ', round(np.mean(list_HMM_msePredict), 3))
            print('mean PMM_msePredict = ', round(np.mean(list_PMM_msePredict), 3))

        # dessin des moyennes
        if nbsamples>1: # pas de dessin possible
            aPlot.plot = True
        numpy_dir  = rf.set_dir(data_dir, 'Numpy')

        PMM_tabMeanMSEInstantFilterPredict_X = np.mean(PMM_tabMSEInstantFilterPredict_X, axis=0)
        HMM_tabMeanMSEInstantFilterPredict_X = np.mean(HMM_tabMSEInstantFilterPredict_X, axis=0)
        PMM_tabStdMSEInstantFilterPredict_X  = np.std( PMM_tabMSEInstantFilterPredict_X, axis=0)
        HMM_tabStdMSEInstantFilterPredict_X  = np.std( HMM_tabMSEInstantFilterPredict_X, axis=0)
        diffNum_PMM_HMM_FilterPredict        = HMM_tabMeanMSEInstantFilterPredict_X-PMM_tabMeanMSEInstantFilterPredict_X
        diffnormNum_PMM_HMM_FilterPredict    = diffNum_PMM_HMM_FilterPredict/PMM_tabMeanMSEInstantFilterPredict_X
        PMM_tabMeanMSEInstantFilterPredict_Y = np.mean(PMM_tabMSEInstantFilterPredict_Y, axis=0)
        HMM_tabMeanMSEInstantFilterPredict_Y = np.mean(HMM_tabMSEInstantFilterPredict_Y, axis=0)
        PMM_tabStdMSEInstantFilterPredict_Y  = np.std( PMM_tabMSEInstantFilterPredict_Y, axis=0)
        HMM_tabStdMSEInstantFilterPredict_Y  = np.std( HMM_tabMSEInstantFilterPredict_Y, axis=0)
        
        # plot instantaneous Mean MSE for prediction
        aPlot.PlotInstant_NumMSE(    'NumInstantMeanMSE_FilterPredict_X', PMM_tabMeanMSEInstantFilterPredict_X, PMM_tabStdMSEInstantFilterPredict_X, HMM_tabMeanMSEInstantFilterPredict_X, HMM_tabStdMSEInstantFilterPredict_X)
        aPlot.PlotInstant_NumMSE(    'NumInstantMeanMSE_FilterPredict_Y', PMM_tabMeanMSEInstantFilterPredict_Y, PMM_tabStdMSEInstantFilterPredict_Y, HMM_tabMeanMSEInstantFilterPredict_Y, HMM_tabStdMSEInstantFilterPredict_Y)
        aPlot.PlotInstantDiff_NumMSE('NumInstantDiffMSE_FilterPredict', diffNum_PMM_HMM_FilterPredict)
        
        # Sauvegarde dans un fichier
        filename = os.path.join(numpy_dir, 'NumInstantDiffMSE_FilterPredict'+f'_{nbsamples}_{indStartPredict}_{nbExp}.npy')
        with open(filename, 'wb') as f:
            np.savez(f, PMM_tabMeanMSEInstantFilterPredict_X = PMM_tabMeanMSEInstantFilterPredict_X, \
                        PMM_tabStdMSEInstantFilterPredict_X  = PMM_tabStdMSEInstantFilterPredict_X, \
                        HMM_tabMeanMSEInstantFilterPredict_X = HMM_tabMeanMSEInstantFilterPredict_X, \
                        HMM_tabStdMSEInstantFilterPredict_X  = HMM_tabStdMSEInstantFilterPredict_X, \
                        diffNum_PMM_HMM_FilterPredict      =diffNum_PMM_HMM_FilterPredict, \
                        diffnormNum_PMM_HMM_FilterPredict  =diffnormNum_PMM_HMM_FilterPredict,
                        PMM_tabMeanMSEInstantFilterPredict_Y = PMM_tabMeanMSEInstantFilterPredict_Y, \
                        PMM_tabStdMSEInstantFilterPredict_Y  = PMM_tabStdMSEInstantFilterPredict_Y, \
                        HMM_tabMeanMSEInstantFilterPredict_Y = HMM_tabMeanMSEInstantFilterPredict_Y, \
                        HMM_tabStdMSEInstantFilterPredict_Y  = HMM_tabStdMSEInstantFilterPredict_Y)

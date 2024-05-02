#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import typing
import argparse
import pickle
import secrets # pour le générateur aléatoire
import pprint
pp = pprint.PrettyPrinter(width=40)

import numpy  as np

import tools.read_file                    as    rf
from   settings.constantes                import *
from   tools.plot                         import *
from   tools.Param_PMMKalman1D_mean0_var1 import Param_PMMKalman1D_mean0_var1


class PMMKalman1D_mean0_var1:

    def __init__(self, racine: str, repobase : str, saveFigures: bool, verbose: int) -> None:

        self.data_dir    = os.path.normpath(os.path.join(racine, repobase))
        self.repobase    = repobase
        self.saveFigures = saveFigures
        self.verbose     = verbose
        self.plot_dir = rf.set_dir(self.data_dir, 'Plot')
        # print('self.data_dir=', self.data_dir)
        # print('self.plot_dir=', self.plot_dir)

    def reinitSeed(self):
        # On stocke le seed secret generé aléatoirement
        self.__seed = secrets.randbits(128)

    def simulg(self, nbsamples: int, paramSimul : Param_PMMKalman1D_mean0_var1) -> tuple[float, float]:
        rng = np.random.default_rng(self.__seed)
        # the first one
        znp1 = rng.multivariate_normal(paramSimul.get_Mu0(), paramSimul.get_Gamma0(), 1, check_valid='warn')[0]
        yield znp1
        # the following
        for n in range(1, nbsamples):
            wnp1 = rng.multivariate_normal(paramSimul.get_MuNoise(), paramSimul.get_GammaNoise(), 1, check_valid='warn')[0]
            # print(paramSimul.get_A())
            # print(znp1)
            # print(paramSimul.get_A().dot(znp1))
            # print(paramSimul.get_B().dot(wnp1))
            
            znp1 = paramSimul.get_A().dot(znp1) + paramSimul.get_B().dot(wnp1)
            # print('type znp1=', type(znp1))
            # print('shape znp1=', znp1.shape)
            # input(',nwxb,nbwx')
            yield znp1

    def filterg(self, nbsamples: int, paramSimul: Param_PMMKalman1D_mean0_var1, paramFilter: Param_PMMKalman1D_mean0_var1) \
                            -> tuple[float, float, float, float]:
        # depuis la page 5 du papier http://www-public.int-evry.fr/~pieczyn/A61.pdf
        generatorSimul = self.simulg(nbsamples, paramSimul)
        # the first
        xnp1, ynp1      = next(generatorSimul)
        xfilternp1      = paramFilter.get_Mu0()[0]
        sigma2filternp1 = paramFilter.get_Gamma0()[0, 0]
        # print(xnp1, ynp1)
        # print('xfilternp1=', xfilternp1)
        # print('sigma2filternp1=', sigma2filternp1)
       
        yield xnp1, ynp1, xfilternp1, sigma2filternp1
        # the following
        # print('A=', paramFilter.get_A())
        # print('A13=', paramFilter.get_A()[:, 0])
        # print('shape A13=', paramFilter.get_A()[:, 0].shape)
        A13 = paramFilter.get_A()[:, 0][:, np.newaxis] # orientation colonne
        # print('A13=', A13)
        # print('shape A13=', A13.shape)
        # input('filter')
        A24 = paramFilter.get_A()[:, 1][:, np.newaxis] # orientation colonne
        for n in range(1, nbsamples):
            # Parameters for Znp1 | Y1^n Gaussian law (prediction)
            m = A13*xfilternp1 + A24*ynp1                                              # Eq 2.6
            S = np.dot(A13, np.dot(sigma2filternp1, A13.T)) + paramFilter.get_BBt()    # Eq 2.7
            # les nouvelles donnéesa rrivent
            xnp1, ynp1 = next(generatorSimul)
            # Parameters for Xnp1 | Y1^n Gaussian law
            xfilternp1      = S[0,1]/S[1,1]*(ynp1-m[1,0]) + m[0,0]                     # Eq 2.8
            sigma2filternp1 = S[0,0]-S[0,1]/S[1,1]*S[1,0]                              # Eq 2.9
            # print('xfilternp1=', xfilternp1)
            # print('sigma2filternp1=', sigma2filternp1)
            # input('filter')
            yield xnp1, ynp1, xfilternp1, sigma2filternp1
    
    def predictg(self, nbsamples: int, indStartPredict: int, paramSimul: Param_PMMKalman1D_mean0_var1, \
                        paramFilter: Param_PMMKalman1D_mean0_var1, paramPredict: Param_PMMKalman1D_mean0_var1) -> tuple[float, float, float, float, float, float] :
        
        # on filtre jusqu'à l'indice indStartPredict
        generatorFilter = self.filterg(nbsamples, paramSimul, paramFilter)
        for i in range(min(nbsamples, indStartPredict+1)):
            xnp1, ynp1, xfilternp1, sigma2filternp1 = next(generatorFilter)
            xpredictnp1      = xfilternp1       # à ce stade, on recopie le filtrage
            sigma2predictnp1 = sigma2filternp1  # à ce stade, on recopie le filtrage
            yield  xnp1, ynp1, xfilternp1, sigma2filternp1, xpredictnp1, sigma2predictnp1
        # on conserve la trace du dernier filtré
        ynp1_indStartPredict            = ynp1
        xfilternp1_indStartPredict      = xfilternp1
        sigma2filternp1_indStartPredict = sigma2filternp1

        # ensuite on filtre et on prédit simultanément
        PSI           = np.array([[sigma2filternp1+xfilternp1**2, xfilternp1*ynp1], [ynp1*xfilternp1, ynp1*ynp1]])
        generatorPsi  = paramPredict.Psig(nbsamples-indStartPredict-1, PSI) # Generateur concernant PSI
        generatorPowA = paramPredict.powerAg(nbsamples-indStartPredict-1)   # Generateur concernant A^k
        for i in range(indStartPredict+1, nbsamples):
            Ak               = next(generatorPowA)
            xpredictnp1      = Ak[0, 0] * xfilternp1_indStartPredict + Ak[0, 1] * ynp1_indStartPredict # on implémente les formules du papier (réécrites dans le rapport)
            sigma2predictnp1 = next(generatorPsi)-xpredictnp1**2

            xnp1, ynp1, xfilternp1, sigma2filternp1 = next(generatorFilter)
            yield  xnp1, ynp1, xfilternp1, sigma2filternp1, xpredictnp1, sigma2predictnp1


def Experiment(aPMMKalman1D_mean0_var1:PMMKalman1D_mean0_var1, paramSimul:Param_PMMKalman1D_mean0_var1, paramFilter:Param_PMMKalman1D_mean0_var1, paramPredict:Param_PMMKalman1D_mean0_var1, \
                    nbsamples:int, indStartPredict:int, numExp:int, plot: bool, strparam:str, strparamValue:str, verbose: int) -> tuple[float, float]:
    
    strSimul   = 'PMM'
    if paramSimul.is_MatCov_HMM():   strSimul   = 'HMM'
    strFilter  = 'PMM'
    if paramFilter.is_MatCov_HMM():  strFilter  = 'HMM'
    strPredict = 'PMM'
    if paramPredict.is_MatCov_HMM(): strPredict = 'HMM'

    t = range(0, nbsamples)

    # # 2. Simulation of data according to the model
    # generatorSimul = aPMMKalman1D_mean0_var1.simulg(nbsamples, paramSimul)
    # # for x, y in generatorSimul:
    # #     print('x simul=', x, ', y simul=', y)
    # tabSimul = np.array([list(ele) for ele in list(generatorSimul)])
    # if plot:
    #     dictFigure = {
    #         'title'           : strSimul+' simulation ',
    #         'filename'        : 'Simul'+strSimul+f'_{nbsamples}.png',
    #         'tWindow'         : t, # don't change this
    #         'without2sigma'   : without2sigma,
    #         'plot_dir'        : aPMMKalman1D_mean0_var1.plot_dir,
    #         'save'            : saveFigures,
    #         'msefilter'       : None,
    #         'msepredict'      : None,
    #         'indStartPredict' : None}
    #     PlotX(tabSimul, dictFigure, strparam, strparamValue)
    
    # # 3. Simulation and filtering of data according to the model
    # generatorFilter = aPMMKalman1D_mean0_var1.filterg(nbsamples, paramSimul=paramSimul, paramFilter=paramFilter)
    # # for xsimul, ysimul, xfilter, sigma2filter in generatorFilter:
    # #     print('x simul=', xsimul, ', y simul=', ysimul, ', xfilter=', xfilter, ', sigma2filter=', sigma2filter)
    # tabFilter = np.array([list(ele) for ele in list(generatorFilter)])
    # mseFilter = (np.square(tabFilter[:, 2]-tabFilter[:, 0])).mean()
    # if verbose>0: print('  mse ' + strFilter + ' filter  = ', mseFilter)
    # if plot:
    #     dictFigure = {
    #         'title'           : strSimul+' simulation ; '+strFilter+' filtering',
    #         'filename'        : 'Simul'+strSimul+'_Filter'+strFilter+f'_{nbsamples}_'+str(numExp)+'.png',
    #         'tWindow'         : t, # don't change this
    #         'without2sigma'   : without2sigma,
    #         'plot_dir'        : aPMMKalman1D_mean0_var1.plot_dir,
    #         'save'            : saveFigures,
    #         'msefilter'       : mseFilter,
    #         'msepredict'      : None,
    #         'indStartPredict' : None}
    #     PlotX(tabFilter, dictFigure, strparam, strparamValue)

    # 4. Simulation, filtering and prediction of data according to the model
    generatorPrediction = aPMMKalman1D_mean0_var1.predictg(nbsamples, indStartPredict, paramSimul=paramSimul, paramFilter=paramFilter, paramPredict=paramPredict)
    # for xsimul, ysimul, xfilter, sigma2filter, xpredict, sigma2predict in generatorPrediction:
    #     print('x simul=', xsimul, ', y simul=', ysimul, 'xfilter=', xfilter, ', sigma2filter=', sigma2filter, ', xpredict=', xpredict, ', sigma2predict=', sigma2predict)
    tabPredict = np.array([list(ele) for ele in list(generatorPrediction)])
    mseFilter  = (np.square(tabPredict[:, 2]-tabPredict[:, 0])).mean()
    msePredict = (np.square(tabPredict[:, 4]-tabPredict[:, 0])).mean()
    if len(tabPredict[indStartPredict+1:, 4])>0:
        msePredict = (np.square(tabPredict[indStartPredict+1:, 4]-tabPredict[indStartPredict+1:, 0])).mean() # on ne calcule l'erreur de prédiction que sur la partie prédite
    if verbose>0: print('  mse ' + strPredict + ' predict = ', msePredict)
    if plot:
        dictFigure = {
            'title'           : strSimul+' simulation ; '+strFilter+' filtering ; '+strPredict+' prediction',
            'filename'        : 'Simul'+strSimul+'_Filter'+strFilter+'_Predict'+strPredict+f'_{nbsamples}_'+str(numExp)+'.png',
            'tWindow'         : t, # don't change this
            'without2sigma'   : without2sigma,
            'plot_dir'        : aPMMKalman1D_mean0_var1.plot_dir,
            'save'            : saveFigures,
            'msefilter'       : None,
            'msepredict'      : msePredict,
            'indStartPredict' : indStartPredict}
        PlotX(tabPredict, dictFigure, strparam)

    return mseFilter, msePredict, np.square(tabPredict[:, 2]-tabPredict[:, 0]), np.square(tabPredict[:, 4]-tabPredict[:, 0])


if __name__ == '__main__':
    
    # python prg/PMM_1D_mean0_var1.py --nbsamples 100 --indStartPredict 90 --saveFigures --without2sigma  --verbose 2
    # python prg/PMM_1D_mean0_var1.py --nbsamples 100 --indStartPredict 90 --saveFigures  --verbose 0 --nbExp 500

    #-------------------------- PARSER d'OPTIONS -----------------------#
    parser = argparse.ArgumentParser(description='Pairwise Gaussion Kalman Filter - 1D, mean 0, var 1.')
    addParseToParser(parser, ['repobase', 'nbsamples', 'indStartPredict', 'saveFigures', 'without2sigma', 'nbExp'])
    args   = parser.parse_args()

    racine          = ''
    repobase        = args.repobase
    nbsamples       = args.nbsamples
    indStartPredict = args.indStartPredict
    saveFigures     = args.saveFigures
    without2sigma   = args.without2sigma
    nbExp           = args.nbExp
    verbose         = args.verbose
    if verbose>1: print('args=', args)

    # if indStartPredict >= nbsamples: indStartPredict = nbsamples-10
    plot = True
    if nbExp>3: 
        verbose = 0
        plot    = False

    print('nbsamples       =', nbsamples)
    print('indStartPredict =', indStartPredict)
    print('nbExp           =', nbExp)
    print('verbose         =', verbose)

    #--------------------------- ALGORITHM ----------------------#

    # Paramètres des figures 2 et 3 du papier Escudier et al 2023
    a, b = 0.9, -0.2
    c, d, e = a*b*b, a*b, a*b-0.4
    strparam = r'$a=0.9,b=-0.2,c=ab^2,d=ab,e=ab-0.4$'

    # Paramètres des figures 4 et 5 du papier Escudier et al 2023
    a, b = 0.9, -0.2
    c, d, e = a*b*b, a*b-0.2, a*b-0.4
    strparam = r'$a=0.9,b=-0.2,c=ab^2,d=ab-0.2,e=ab-0.4$'

    # Modèle HMM
    a, b = 0.9, -0.2
    c, d, e = a*b*b, a*b+0.1, a*b-0.4
    strparam = r'$a=0.9,b=-0.2,c=ab^2,d=ab+0.1,e=ab-0.4$'
    

    # tableaux pour les stats et les plot
    PMM_PMM_PMM_tabMSEInstantFilter  = np.zeros(shape=(nbExp, nbsamples))
    PMM_PMM_HMM_tabMSEInstantFilter  = np.zeros(shape=(nbExp, nbsamples))
    PMM_HMM_HMM_tabMSEInstantFilter  = np.zeros(shape=(nbExp, nbsamples))
    PMM_PMM_PMM_tabMSEInstantPredict = np.zeros(shape=(nbExp, nbsamples))
    PMM_PMM_HMM_tabMSEInstantPredict = np.zeros(shape=(nbExp, nbsamples))
    PMM_HMM_HMM_tabMSEInstantPredict = np.zeros(shape=(nbExp, nbsamples))
    list_PMM_PMM_PMM_mseFilter  = []
    list_PMM_PMM_PMM_msePredict = []
    list_PMM_PMM_HMM_mseFilter  = []
    list_PMM_PMM_HMM_msePredict = []
    list_PMM_HMM_HMM_mseFilter  = []
    list_PMM_HMM_HMM_msePredict = []

    # 1. Models definition (set the parameters) an verification
    Param_PMM = Param_PMMKalman1D_mean0_var1(a=a, b=b, c=c,     d=d,   e=e)
    Param_HMM = Param_PMMKalman1D_mean0_var1(a=a, b=b, c=a*b*b, d=a*b, e=a*b)
    if Param_PMM.is_GammaOK()==False or Param_HMM.is_GammaOK()==False:
        print('Unacceptable model! --> EXIT')
        exit(1)
    strparamValue = Param_PMM.get_abcde_Str()

    # Objet réunissant tous les calculs sur un PMM 1D de moyenne 0 et variance 1
    aPMMKalman1D_mean0_var1 = PMMKalman1D_mean0_var1(racine, repobase, saveFigures, verbose)

    # Loop on experiments for mean results
    for numExp in range(nbExp):
        if verbose>0: print('Exp #'+str(numExp+1)+'/'+str(nbExp))

        # ré-init de la seed du generateur alétoire pour garantir des séries différentes
        aPMMKalman1D_mean0_var1.reinitSeed()

        ################################################################################################
        # Filtering/predicting of data according to the model
        ################################################################################################

        PMM_PMM_PMM_mseFilter, PMM_PMM_PMM_msePredict, PMM_PMM_PMM_tabMSEInstantFilter[numExp, :], PMM_PMM_PMM_tabMSEInstantPredict[numExp, :] = \
                            Experiment(aPMMKalman1D_mean0_var1, Param_PMM, Param_PMM, Param_PMM, nbsamples, indStartPredict, numExp, plot, strparam, strparamValue, verbose)

        PMM_PMM_HMM_mseFilter, PMM_PMM_HMM_msePredict, PMM_PMM_HMM_tabMSEInstantFilter[numExp, :], PMM_PMM_HMM_tabMSEInstantPredict[numExp, :] = \
                            Experiment(aPMMKalman1D_mean0_var1, Param_PMM, Param_PMM, Param_HMM, nbsamples, indStartPredict, numExp, plot, strparam, strparamValue, verbose)

        PMM_HMM_HMM_mseFilter, PMM_HMM_HMM_msePredict, PMM_HMM_HMM_tabMSEInstantFilter[numExp, :], PMM_HMM_HMM_tabMSEInstantPredict[numExp, :] = \
                            Experiment(aPMMKalman1D_mean0_var1, Param_PMM, Param_HMM, Param_HMM, nbsamples, indStartPredict, numExp, plot, strparam, strparamValue, verbose)

        list_PMM_PMM_PMM_mseFilter.append( PMM_PMM_PMM_mseFilter)
        list_PMM_PMM_PMM_msePredict.append(PMM_PMM_PMM_msePredict)
        list_PMM_PMM_HMM_mseFilter.append( PMM_PMM_HMM_mseFilter)
        list_PMM_PMM_HMM_msePredict.append(PMM_PMM_HMM_msePredict)
        list_PMM_HMM_HMM_mseFilter.append( PMM_HMM_HMM_mseFilter)
        list_PMM_HMM_HMM_msePredict.append(PMM_HMM_HMM_msePredict)
    
    if nbExp>1:
        print('mean PMM_PMM_PMM_mseFilter  = ', round(np.mean(list_PMM_PMM_PMM_mseFilter ), 2))
        print('mean PMM_PMM_PMM_msePredict = ', round(np.mean(list_PMM_PMM_PMM_msePredict), 2))
        print('mean PMM_PMM_HMM_mseFilter  = ', round(np.mean(list_PMM_PMM_HMM_mseFilter ), 2))
        print('mean PMM_PMM_HMM_msePredict = ', round(np.mean(list_PMM_PMM_HMM_msePredict), 2))
        print('mean PMM_HMM_HMM_mseFilter  = ', round(np.mean(list_PMM_HMM_HMM_mseFilter ), 2))
        print('mean PMM_HMM_HMM_msePredict = ', round(np.mean(list_PMM_HMM_HMM_msePredict), 2))

    data_dir = os.path.normpath(os.path.join(racine, repobase))
    plot_dir = rf.set_dir(data_dir, 'Plot')
    # plot instantaneous Mean MSE for filter
    PlotInstant(plot_dir, 'InstantMeanMSE_Filter',  indStartPredict, strparam, strparamValue, PMM_PMM_PMM_tabMSEInstantFilter,  PMM_PMM_HMM_tabMSEInstantFilter,  PMM_HMM_HMM_tabMSEInstantFilter)
    # plot instantaneous Mean MSE for prediction
    PlotInstant(plot_dir, 'InstantMeanMSE_Predict', indStartPredict, strparam, strparamValue, PMM_PMM_PMM_tabMSEInstantPredict, PMM_PMM_HMM_tabMSEInstantPredict, PMM_HMM_HMM_tabMSEInstantPredict)
    PlotInstantRatio(plot_dir, 'InstantRatioMSE_Predict', indStartPredict, strparam, strparamValue, PMM_PMM_PMM_tabMSEInstantPredict, PMM_HMM_HMM_tabMSEInstantPredict)

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import typing
import argparse
import pickle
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
        
        # On stocke le seed
        np.random.seed(None)
        self.inital_state_rng = np.random.get_state()# get the initial state of the RNG

    def simulg(self, nbsamples: int, paramPMMSimul : Param_PMMKalman1D_mean0_var1) -> tuple[float, float]:
        np.random.set_state(self.inital_state_rng)
        znp1 = np.random.multivariate_normal(paramPMMSimul.get_Mu0(), paramPMMSimul.get_Gamma0(), 1)[0].T
        yield znp1
        # the following
        for n in range(1, nbsamples):
            wnp1 = np.random.multivariate_normal(paramPMMSimul.get_MuNoise(), paramPMMSimul.get_GammaNoise(), 1)[0]
            znp1 = np.dot(paramPMMSimul.get_A(), znp1) + np.dot(paramPMMSimul.get_B(), wnp1)
            yield znp1

    def filterg(self, nbsamples: int, paramPMMSimul: Param_PMMKalman1D_mean0_var1, paramPMMFilter: Param_PMMKalman1D_mean0_var1) \
                            -> tuple[float, float, float, float]:
        # depuis la page 5 du papier http://www-public.int-evry.fr/~pieczyn/A61.pdf
        generatorSimul = self.simulg(nbsamples, paramPMMSimul)
        # the first
        xnp1, ynp1     = next(generatorSimul)
        xfilternp1     = paramPMMFilter.get_Mu0()[0]
        sigma2filternp1 = paramPMMFilter.get_Gamma0()[0, 0]
        # print('xfilternp1=', xfilternp1)
        # print('sigma2filternp1=', sigma2filternp1)
        yield xnp1, ynp1, xfilternp1, sigma2filternp1
        # the following
        A13 = paramPMMFilter.get_A()[:, 0][:, np.newaxis] # orientation colonne
        A24 = paramPMMFilter.get_A()[:, 1][:, np.newaxis] # orientation colonne
        for n in range(1, nbsamples):
            xnp1, ynp1 = next(generatorSimul)
            # Parameters for Znp1 | Y1^n Gaussian law
            m = A13*xfilternp1 + A24*ynp1                                              # Eq 2.6
            S = np.dot(A13, np.dot(sigma2filternp1, A13.T)) + paramPMMFilter.get_BBt() # Eq 2.7
            # Parameters for Xnp1 | Y1^n Gaussian law
            xfilternp1      = S[0,1]/S[1,1]*(ynp1-m[1,0]) + m[0,0]                     # Eq 2.8
            sigma2filternp1 = S[0,0]-S[0,1]/S[1,1]*S[1,0]                              # Eq 2.9
            yield xnp1, ynp1, xfilternp1, sigma2filternp1
    
    def predictg(self, nbsamples: int, indStartPredict: int, paramPMMSimul: Param_PMMKalman1D_mean0_var1, \
                        paramPMMFilter: Param_PMMKalman1D_mean0_var1, paramPMMPredict: Param_PMMKalman1D_mean0_var1) \
                            -> tuple[float, float, float, float] :
        
        # on filtre jusqu'à l'indice indStartPredict
        generatorFilter = self.filterg(nbsamples=nbsamples, paramPMMSimul=paramPMMSimul, paramPMMFilter=paramPMMFilter)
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
        generatorPsi  = paramPMMPredict.Psig(nbsamples-indStartPredict-1, PSI) # Generateur concernant PSI
        generatorPowA = paramPMMPredict.powerAg(nbsamples-indStartPredict-1)   # Generateur concernant A^k
        for i in range(indStartPredict+1, nbsamples):
            Ak               = next(generatorPowA)
            xpredictnp1      = Ak[0, 0] * xfilternp1_indStartPredict + Ak[0, 1] * ynp1_indStartPredict # on implémente les formules du papier (réécrites dans le rapport)
            sigma2predictnp1 = next(generatorPsi)-xpredictnp1**2

            xnp1, ynp1, xfilternp1, sigma2filternp1 = next(generatorFilter)
            yield  xnp1, ynp1, xfilternp1, sigma2filternp1, xpredictnp1, sigma2predictnp1


def Experiment(paramPMMSimul:Param_PMMKalman1D_mean0_var1, paramPMMFilter:Param_PMMKalman1D_mean0_var1, paramPMMPredict:Param_PMMKalman1D_mean0_var1, \
                    nbsamples:int, indStartPredict:int, numExp:int, plot: bool, strparam:str, verbose: int) -> tuple[float, float]:
    
    strSimul   = 'PMM'
    if paramPMMSimul.is_MatCov_HMM():   strSimul   = 'HMM'
    strFilter  = 'PMM'
    if paramPMMFilter.is_MatCov_HMM():  strFilter  = 'HMM'
    strPredict = 'PMM'
    if paramPMMPredict.is_MatCov_HMM(): strPredict = 'HMM'

    t = range(0, nbsamples)

    # 2. Simulation of data according to the model
    generatorSimul = aPMMKalman1D_mean0_var1.simulg(nbsamples, paramPMMSimul)
    # for x, y in generatorSimul:
    #     print('x simul=', x, ', y simul=', y)
    tabSimul = np.array([list(ele) for ele in list(generatorSimul)])
    if plot:
        dictFigure = {
            'title'           : strSimul+' simulation ',
            'filename'        : 'Simul'+strSimul+f'_{nbsamples}.png',
            'tWindow'         : t, # don't change this
            'without2sigma'   : without2sigma,
            'plot_dir'        : aPMMKalman1D_mean0_var1.plot_dir,
            'save'            : saveFigures,
            'msefilter'       : None,
            'msepredict'      : None,
            'indStartPredict' : None}
        PlotX(tabSimul, dictFigure, strparam)
    
    # 3. Simulation and filtering of data according to the model
    generatorFilter = aPMMKalman1D_mean0_var1.filterg(nbsamples, paramPMMSimul=paramPMMSimul, paramPMMFilter=paramPMMFilter)
    # for xsimul, ysimul, xfilter, sigma2filter in generatorFilter:
    #     print('x simul=', xsimul, ', y simul=', ysimul, ', xfilter=', xfilter, ', sigma2filter=', sigma2filter)
    tabFilter = np.array([list(ele) for ele in list(generatorFilter)])
    mseFilter = (np.square(tabFilter[:, 2]-tabFilter[:, 0])).mean()

    if verbose>0: print('  mse ' + strFilter + ' filter  = ', mseFilter)
    if plot:
        dictFigure = {
            'title'           : strSimul+' simulation ; '+strFilter+' filtering',
            'filename'        : 'Simul'+strSimul+'_Filter'+strFilter+f'_{nbsamples}_'+str(numExp)+'.png',
            'tWindow'         : t, # don't change this
            'without2sigma'   : without2sigma,
            'plot_dir'        : aPMMKalman1D_mean0_var1.plot_dir,
            'save'            : saveFigures,
            'msefilter'       : mseFilter,
            'msepredict'      : None,
            'indStartPredict' : None}
        PlotX(tabFilter, dictFigure, strparam)

    # 4. Simulation, filtering and prediction of data according to the model
    generatorPrediction = aPMMKalman1D_mean0_var1.predictg(nbsamples, indStartPredict, paramPMMSimul=paramPMMSimul, paramPMMFilter=paramPMMFilter, paramPMMPredict=paramPMMPredict)
    # for xsimul, ysimul, xfilter, sigma2filter, xpredict, sigma2predict in generatorPrediction:
    #     print('x simul=', xsimul, ', y simul=', ysimul, 'xfilter=', xfilter, ', sigma2filter=', sigma2filter, ', xpredict=', xpredict, ', sigma2predict=', sigma2predict)
    tabPredict = np.array([list(ele) for ele in list(generatorPrediction)])
    msePredict = 0.0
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

    return mseFilter, msePredict, np.square(tabFilter[:, 2]-tabFilter[:, 0]), np.square(tabPredict[:, 4]-tabPredict[:, 0])


if __name__ == '__main__':
    
    # python prg/PMMKalman1D_mean0_var1.py --nbsamples 100 --indStartPredict 90 --saveFigures --without2sigma  --verbose 2
    # python prg/PMMKalman1D_mean0_var1.py --nbsamples 100 --indStartPredict 90 --saveFigures  --verbose 0 --nbExp 500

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
    # a, b = 0.9, -0.2
    # c, d, e = a*b*b, a*b, a*b-0.4
    # strparam = r'$a=0.9,b=-0.2,c=a*b*b,d=a*b,e=a*b-0.4$'

    # Paramètres des figures 4 et 5 du papier Escudier et al 2023
    a, b = 0.9, -0.2
    c, d, e = a*b*b, a*b-0.2, a*b-0.4
    strparam = r'$a=0.9,b=-0.2,c=a*b*b,d=a*b-0.2,e=a*b-0.4$'

    # Modèle HMM
    # a, b = 0.9, -0.2
    # c, d, e = a*b*b, a*b, a*b
    # strparam = r'$a=0.9,b=-0.2,c=a*b*b,d=a*b,e=a*b$'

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
    
     # 1. Models definition (set the parameters)
    Param_PMM_PMM = Param_PMMKalman1D_mean0_var1(a=a, b=b, c=c,     d=d,   e=e)
    Param_PMM_HMM = Param_PMMKalman1D_mean0_var1(a=a, b=b, c=a*b*b, d=a*b, e=a*b)
    
     # boucle sur les experiences
    for numExp in range(nbExp):
        if verbose>0: print('Exp #'+str(numExp+1)+'/'+str(nbExp))
        
        # Objet réunissant tous les calculs sur un PMMalman 1D de moyenne 0 et variance 1
        aPMMKalman1D_mean0_var1 = PMMKalman1D_mean0_var1(racine, repobase, saveFigures, verbose)

        ################################################################################################
        # Filtering/predicting of data according to the model
        ################################################################################################

        PMM_PMM_PMM_mseFilter, PMM_PMM_PMM_msePredict, PMM_PMM_PMM_tabMSEInstantFilter[numExp, :], PMM_PMM_PMM_tabMSEInstantPredict[numExp, :] = \
                            Experiment(Param_PMM_PMM, Param_PMM_PMM, Param_PMM_PMM, nbsamples, indStartPredict, numExp, plot, strparam, verbose)
        PMM_PMM_HMM_mseFilter, PMM_PMM_HMM_msePredict, PMM_PMM_HMM_tabMSEInstantFilter[numExp, :], PMM_PMM_HMM_tabMSEInstantPredict[numExp, :] = \
                            Experiment(Param_PMM_PMM, Param_PMM_PMM, Param_PMM_HMM, nbsamples, indStartPredict, numExp, plot, strparam, verbose)
        PMM_HMM_HMM_mseFilter, PMM_HMM_HMM_msePredict, PMM_HMM_HMM_tabMSEInstantFilter[numExp, :], PMM_HMM_HMM_tabMSEInstantPredict[numExp, :] = \
                            Experiment(Param_PMM_PMM, Param_PMM_HMM, Param_PMM_HMM, nbsamples, indStartPredict, numExp, plot, strparam, verbose)

        list_PMM_PMM_PMM_mseFilter.append( PMM_PMM_PMM_mseFilter)
        list_PMM_PMM_PMM_msePredict.append(PMM_PMM_PMM_msePredict)
        list_PMM_PMM_HMM_mseFilter.append( PMM_PMM_HMM_mseFilter)
        list_PMM_PMM_HMM_msePredict.append(PMM_PMM_HMM_msePredict)
        list_PMM_HMM_HMM_mseFilter.append( PMM_HMM_HMM_mseFilter)
        list_PMM_HMM_HMM_msePredict.append(PMM_HMM_HMM_msePredict)
    
    if nbExp>1:
        print('mean PMM_PMM_PMM_mseFilter  = ', np.mean(list_PMM_PMM_PMM_mseFilter ))
        print('mean PMM_PMM_PMM_msePredict = ', np.mean(list_PMM_PMM_PMM_msePredict))
        print('mean PMM_PMM_HMM_mseFilter  = ', np.mean(list_PMM_PMM_HMM_mseFilter ))
        print('mean PMM_PMM_HMM_msePredict = ', np.mean(list_PMM_PMM_HMM_msePredict))
        print('mean PMM_HMM_HMM_mseFilter  = ', np.mean(list_PMM_HMM_HMM_mseFilter ))
        print('mean PMM_HMM_HMM_msePredict = ', np.mean(list_PMM_HMM_HMM_msePredict))
 
 
    # strSimul   = 'PMM'
    # if paramPMMSimul.is_MatCov_HMM():   strSimul   = 'HMM'
    # strFilter  = 'PMM'
    # if paramPMMFilter.is_MatCov_HMM():  strFilter  = 'HMM'
    # strPredict = 'PMM'
    # if paramPMMPredict.is_MatCov_HMM(): strPredict = 'HMM'
 
    data_dir = os.path.normpath(os.path.join(racine, repobase))
    plot_dir = rf.set_dir(data_dir, 'Plot')
    # plot instantaneous Mean MSE for filter
    PlotInstant(plot_dir, 'InstantMeanMSE_Filter', indStartPredict, strparam, PMM_PMM_PMM_tabMSEInstantFilter, PMM_PMM_HMM_tabMSEInstantFilter, PMM_HMM_HMM_tabMSEInstantFilter)
    # plot instantaneous Mean MSE for prediction
    PlotInstant(plot_dir, 'InstantMeanMSE_Predict', indStartPredict, strparam, PMM_PMM_PMM_tabMSEInstantPredict, PMM_PMM_HMM_tabMSEInstantPredict, PMM_HMM_HMM_tabMSEInstantPredict)
    
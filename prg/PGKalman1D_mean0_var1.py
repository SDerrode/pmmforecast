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

import tools.read_file                   as    rf
from   settings.constantes               import *
from   tools.plot                        import *
from   tools.Param_PGKalman1D_mean0_var1 import Param_PGKalman1D_mean0_var1


class PGKalman1D_mean0_var1:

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

    def simulg(self, nbsamples: int, paramPGKSimul : Param_PGKalman1D_mean0_var1) -> tuple[float, float]:
        np.random.set_state(self.inital_state_rng)
        znp1 = np.random.multivariate_normal(paramPGKSimul.get_Mu0(), paramPGKSimul.get_Gamma0(), 1)[0].T
        yield znp1
        # the following
        for n in range(1, nbsamples):
            wnp1 = np.random.multivariate_normal(paramPGKSimul.get_MuNoise(), paramPGKSimul.get_GammaNoise(), 1)[0]
            znp1 = np.dot(paramPGKSimul.get_A(), znp1) + np.dot(paramPGKSimul.get_B(), wnp1)
            yield znp1

    def filterg(self, nbsamples: int, paramPGKSimul: Param_PGKalman1D_mean0_var1, paramPGKFilter: Param_PGKalman1D_mean0_var1) \
                            -> tuple[float, float, float, float]:
        # depuis la page 5 du papier http://www-public.int-evry.fr/~pieczyn/A61.pdf
        generatorSimul = self.simulg(nbsamples, paramPGKSimul)
        # the first
        xnp1, ynp1     = next(generatorSimul)
        xfilternp1     = paramPGKFilter.get_Mu0()[0]
        sigma2filternp1 = paramPGKFilter.get_Gamma0()[0, 0]
        # print('xfilternp1=', xfilternp1)
        # print('sigma2filternp1=', sigma2filternp1)
        yield xnp1, ynp1, xfilternp1, sigma2filternp1
        # the following
        A13 = paramPGKFilter.get_A()[:, 0][:, np.newaxis] # orientation colonne
        A24 = paramPGKFilter.get_A()[:, 1][:, np.newaxis] # orientation colonne
        for n in range(1, nbsamples):
            xnp1, ynp1 = next(generatorSimul)
            # Parameters for Znp1 | Y1^n Gaussian law
            m = A13*xfilternp1 + A24*ynp1                                              # Eq 2.6
            S = np.dot(A13, np.dot(sigma2filternp1, A13.T)) + paramPGKFilter.get_BBt() # Eq 2.7
            # Parameters for Xnp1 | Y1^n Gaussian law
            xfilternp1      = S[0,1]/S[1,1]*(ynp1-m[1,0]) + m[0,0]                     # Eq 2.8
            sigma2filternp1 = S[0,0]-S[0,1]/S[1,1]*S[1,0]                              # Eq 2.9
            yield xnp1, ynp1, xfilternp1, sigma2filternp1
    
    def predictg(self, nbsamples: int, nbpredict: int, paramPGKSimul: Param_PGKalman1D_mean0_var1, \
                        paramPGKFilter: Param_PGKalman1D_mean0_var1, paramPGKPredict: Param_PGKalman1D_mean0_var1) \
                            -> tuple[float, float, float, float] :

        # generatorX2 = self.X2g()
        
        # on filtre jusqu'à l'indice nbpredict
        generatorFilter = self.filterg(nbsamples=nbsamples, paramPGKSimul=paramPGKSimul, paramPGKFilter=paramPGKFilter)
        for i in range(nbpredict+1):
            xnp1, ynp1, xfilternp1, sigma2filternp1 = next(generatorFilter)
            xpredictnp1      = xfilternp1       # a ce stade on recopie le filtrage
            sigma2predictnp1 = sigma2filternp1  # a ce stade on recopie le filtrage
            yield  xnp1, ynp1, xfilternp1, sigma2filternp1, xpredictnp1, sigma2predictnp1
        # on conserve la trace du dernier filtré
        ynp1_nbpredict            = ynp1
        xfilternp1_nbpredict      = xfilternp1
        sigma2filternp1_nbpredict = sigma2filternp1
        
        # ensuite on filtre et on prédit simultanément
        generatorPowA = paramPGKPredict.powerAg(nbsamples-nbpredict-1)                # Generateur concernant la puissance de la matrice A
        PSI = np.array([[sigma2filternp1+xfilternp1**2, xfilternp1*ynp1], [ynp1*xfilternp1, ynp1*ynp1]])
        generatorPsi  = paramPGKPredict.Psig(nbsamples-nbpredict-1, PSI) # Generateur concernant PSI
        for i in range(nbpredict+1, nbsamples):
            Ak = next(generatorPowA)
            xpredictnp1      = Ak[0, 0] * xfilternp1_nbpredict + Ak[0, 1] * ynp1_nbpredict # on implémente les formules du papier (revue dans le rapport)
            sigma2predictnp1 = next(generatorPsi)-xpredictnp1**2

            xnp1, ynp1, xfilternp1, sigma2filternp1 = next(generatorFilter)
            yield  xnp1, ynp1, xfilternp1, sigma2filternp1, xpredictnp1, sigma2predictnp1


def Experiment(paramPGKSimul:Param_PGKalman1D_mean0_var1, paramPGKFilter:Param_PGKalman1D_mean0_var1, paramPGKPredict:Param_PGKalman1D_mean0_var1, \
                    nbsamples:int, nbpredict:int, numExp:int, plot: bool, verbose: int) -> tuple[float, float]:
    
    strSimul   = 'PKM'
    if paramPGKSimul.is_MatCov_HMM():   strSimul   = 'CKM'
    strFilter  = 'PKM'
    if paramPGKFilter.is_MatCov_HMM():  strFilter  = 'CKM'
    strPredict = 'PKM'
    if paramPGKPredict.is_MatCov_HMM(): strPredict = 'CKM'
    
    t = range(0, nbsamples)
    
    # 2. Simulation of data according to the model
    generatorSimul = aPGKalman1D_mean0_var1.simulg(nbsamples, paramPGKSimul)
    # for x, y in generatorSimul:
    #     print('x simul=', x, ', y simul=', y)
    tab = np.array([list(ele) for ele in list(generatorSimul)])
    if plot:
        dictFigure = {
            'title'         : strSimul+' simulation ',
            'filename'      : 'Simul'+strSimul+f'_{nbsamples}.png',
            'tWindow'       : t, # don't change this
            'without2sigma' : without2sigma,
            'plot_dir'      : aPGKalman1D_mean0_var1.plot_dir,
            'save'          : saveFigures,
            'msefilter'     : None,
            'msepredict'    : None,
            'nbpredict'      : None}
        PlotX(tab, dictFigure)
    
    # 3. Simulation and filtering of data according to the model
    generatorFilter = aPGKalman1D_mean0_var1.filterg(nbsamples, paramPGKSimul=paramPGKSimul, paramPGKFilter=paramPGKFilter)
    # for xsimul, ysimul, xfilter, sigma2filter in generatorFilter:
    #     print('x simul=', xsimul, ', y simul=', ysimul, ', xfilter=', xfilter, ', sigma2filter=', sigma2filter)
    tab       = np.array([list(ele) for ele in list(generatorFilter)])
    mseFilter = (np.square(tab[:, 2]-tab[:, 0])).mean()
    if verbose>0: print('  mse ' + strFilter + ' filter  = ', mseFilter)
    if plot:
        dictFigure = {
            'title'         : strSimul+' simulation ; '+strFilter+' filtering',
            'filename'      : 'Simul'+strSimul+'_Filter'+strFilter+f'_{nbsamples}_'+str(numExp)+'.png',
            'tWindow'       : t, # don't change this
            'without2sigma' : without2sigma,
            'plot_dir'      : aPGKalman1D_mean0_var1.plot_dir,
            'save'          : saveFigures,
            'msefilter'     : mseFilter,
            'msepredict'    : None,
            'nbpredict'     : None}
        PlotX(tab, dictFigure)

    # 4. Simulation, filtering and prediction of data according to the model
    generatorPrediction = aPGKalman1D_mean0_var1.predictg(nbsamples, nbpredict, paramPGKSimul=paramPGKSimul, paramPGKFilter=paramPGKFilter, paramPGKPredict=paramPGKPredict)
    # for xsimul, ysimul, xfilter, sigma2filter, xpredict, sigma2predict in generatorPrediction:
    #     print('x simul=', xsimul, ', y simul=', ysimul, 'xfilter=', xfilter, ', sigma2filter=', sigma2filter, ', xpredict=', xpredict, ', sigma2predict=', sigma2predict)
    tab        = np.array([list(ele) for ele in list(generatorPrediction)])
    msePredict = (np.square(tab[nbpredict:, 4]-tab[nbpredict:, 0])).mean() # on ne calcule l'erreur de prédiction que sur la partie prédite
    if verbose>0: print('  mse ' + strPredict + ' predict = ', msePredict)
    if plot:
        dictFigure = {
            'title'         : strSimul+' simulation ; '+strFilter+' filtering ; '+strPredict+' prediction',
            'filename'      : 'Simul'+strSimul+'_Filter'+strFilter+'_Predict'+strPredict+f'_{nbsamples}_'+str(numExp)+'.png',
            'tWindow'       : t, # don't change this
            'without2sigma' : without2sigma,
            'plot_dir'      : aPGKalman1D_mean0_var1.plot_dir,
            'save'          : saveFigures,
            'msefilter'     : None,
            'msepredict'    : msePredict,
            'nbpredict'     : nbpredict}
        PlotX(tab, dictFigure)

    return mseFilter, msePredict


if __name__ == '__main__':
    
    # python prg/PGKalman1D_mean0_var1.py --nbsamples 100 --nbpredict 90 --saveFigures --without2sigma  --verbose 2
    # python prg/PGKalman1D_mean0_var1.py --nbsamples 100 --nbpredict 90 --saveFigures  --verbose 0 --nbExp 500

    #-------------------------- PARSER d'OPTIONS -----------------------#
    parser = argparse.ArgumentParser(description='Pairwise Gaussion Kalman Filter - 1D, mean 0, var 1.')
    addParseToParser(parser, ['repobase', 'nbsamples', 'nbpredict', 'saveFigures', 'without2sigma', 'nbExp'])
    args   = parser.parse_args()

    racine        = ''
    repobase      = args.repobase
    nbsamples     = args.nbsamples
    nbpredict     = args.nbpredict
    saveFigures   = args.saveFigures
    without2sigma = args.without2sigma
    nbExp         = args.nbExp
    verbose       = args.verbose
    if verbose>1: print('args=', args)

    if nbpredict >= nbsamples: nbpredict = nbsamples-10
    plot = True
    if nbExp>3: 
        verbose = 0
        plot    = False

    print('nbsamples =', nbsamples)
    print('nbpredict =', nbpredict)
    print('nbExp     =', nbExp)
    print('verbose   =', verbose)

    #--------------------------- ALGORITHM ----------------------#

    # Paramètres des figures 2 et 3 du papier Escudier et al 2023
    a, b = 0.9, -0.2
    c, d, e = a*b*b, a*b, a*b-0.4

    # Paramètres des figures 4 et 5 du papier Escudier et al 2023
    # a, b = 0.9, -0.2
    # c, d, e = a*b*b, a*b-0.2, a*b-0.4

    # Modèle HMM
    # a, b = 0.9, -0.2
    # c, d, e = a*b*b, a*b, a*b

    list_mseFilter_PMM  = []
    list_msePredict_PMM = []
    list_mseFilter_HMM  = []
    list_msePredict_HMM = []
    for numExp in range(nbExp):
        if verbose>0: print('Exp #'+str(numExp+1)+'/'+str(nbExp))
        
        # Objet réunissant tous les calculs sur un PGKalman 1D de moyenne 0 et variance 1
        aPGKalman1D_mean0_var1 = PGKalman1D_mean0_var1(racine, repobase, saveFigures, verbose)

        ################################################################################################
        # Filtering/predicting of data according to the model
        ################################################################################################
        
        # 1. Models definition (set the parameters)
        Param_PGK_PMM = Param_PGKalman1D_mean0_var1(a=a, b=b, c=c,     d=d,   e=e)
        Param_PGK_HMM = Param_PGKalman1D_mean0_var1(a=a, b=b, c=a*b*b, d=a*b, e=a*b)
        
        PMMmseFilter, PMMmsePredict = Experiment(Param_PGK_PMM, Param_PGK_PMM, Param_PGK_PMM, nbsamples, nbpredict, numExp, plot, verbose)
        HMMmseFilter, HMMmsePredict = Experiment(Param_PGK_PMM, Param_PGK_HMM, Param_PGK_HMM, nbsamples, nbpredict, numExp, plot, verbose)
        list_mseFilter_PMM.append( PMMmseFilter)
        list_msePredict_PMM.append(PMMmsePredict)
        list_mseFilter_HMM.append( HMMmseFilter)
        list_msePredict_HMM.append(HMMmsePredict)
    
    if nbExp>1:
        print('mean mseFilter_PMM  = ', np.mean(list_mseFilter_PMM ))
        print('mean msePredict_PMM = ', np.mean(list_msePredict_PMM))
        print('mean mseFilter_HMM  = ', np.mean(list_mseFilter_HMM ))
        print('mean msePredict_HMM = ', np.mean(list_msePredict_HMM))
    
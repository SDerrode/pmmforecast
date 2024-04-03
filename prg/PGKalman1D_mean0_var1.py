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

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from settings.plot_settings import *
from settings.constantes    import *

import tools.read_file         as rf
from tools.Param_PGKalman1D_mean0_var1 import Param_PGKalman1D_mean0_var1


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
    
    def predictg(self, nbsamples: int, npredict: int, paramPGKSimul: Param_PGKalman1D_mean0_var1, \
                        paramPGKFilter: Param_PGKalman1D_mean0_var1, paramPGKPredict: Param_PGKalman1D_mean0_var1) \
                            -> tuple[float, float, float, float] :

        # generatorX2 = self.X2g()
        
        # on filtre jusqu'à l'indice npredict
        generatorFilter = self.filterg(nbsamples=nbsamples, paramPGKSimul=paramPGKSimul, paramPGKFilter=paramPGKFilter)
        for i in range(npredict+1):
            xnp1, ynp1, xfilternp1, sigma2filternp1 = next(generatorFilter)
            xpredictnp1      = xfilternp1       # a ce stade on recopie le filtrage
            sigma2predictnp1 = sigma2filternp1  # a ce stade on recopie le filtrage
            yield  xnp1, ynp1, xfilternp1, sigma2filternp1, xpredictnp1, sigma2predictnp1
        # on conserve la trace du dernier filtré
        ynp1_npredict            = ynp1
        xfilternp1_npredict      = xfilternp1
        sigma2filternp1_npredict = sigma2filternp1
        
        # ensuite on filtre et on prédit simultanément
        generatorPowA = paramPGKPredict.powerAg(nbsamples-npredict-1)                # Generateur concernant la puissance de la matrice A
        PSI = np.array([[sigma2filternp1+xfilternp1**2, xfilternp1*ynp1], [ynp1*xfilternp1, ynp1*ynp1]])
        generatorPsi  = paramPGKPredict.Psig(nbsamples-npredict-1, PSI) # Generateur concernant PSI
        for i in range(npredict+1, nbsamples):
            Ak = next(generatorPowA)
            xpredictnp1      = Ak[0, 0] * xfilternp1_npredict + Ak[0, 1] * ynp1_npredict # on implémente les formules du papier (revue dans le rapport)
            sigma2predictnp1 = next(generatorPsi)-xpredictnp1**2

            xnp1, ynp1, xfilternp1, sigma2filternp1 = next(generatorFilter)
            yield  xnp1, ynp1, xfilternp1, sigma2filternp1, xpredictnp1, sigma2predictnp1


def PlotX(tab, dictFigure):

    nbsample, nbcols = tab.shape

    x             = tab[:, 0]
    y             = tab[:, 1]
    xfilter       = []
    sigma2filter  = []
    xpredict      = []
    sigma2predict = []
    if nbcols >= 4: # alors il y a filtrage
        xfilter       = tab[:, 2]
        sigma2filter  = tab[:, 3]
    if nbcols >= 6 :# alors il y a prediction
        xpredict      = tab[:, 4]
        sigma2predict = tab[:, 5]

    trange = dictFigure['tWindow']
    fig, ax = plt.subplots(1, 1, figsize=(6, 2.5), facecolor=facecolor)
    ax.plot(trange, x[trange],       label='Simulated x', color=colorcycle[0], linewidth=1.0)
    if len(xfilter)>0:
        ax.plot(trange, xfilter[trange], label=r'$\text{E}\left[ X_n \left  | y_1^n \right.\right]$', color=colorcycle[1], linewidth=1.0)
        if not dictFigure['without2sigma']:
            miniStd = xfilter[trange]-2.*np.sqrt(sigma2filter[trange])
            maxiStd = xfilter[trange]+2.*np.sqrt(sigma2filter[trange])
            ax.fill_between(trange, miniStd, maxiStd, alpha=0.2, color=colorcycle[1], linewidth=0.5, label=r'$\pm 2 \sigma, \sigma^2=\text{Var}\left[ X_n \left  | y_1^n \right.\right]$')
        if dictFigure['msefilter'] != None:
            text = 'MSE filter='+'{}'.format(round(dictFigure['msefilter'], 3))
            ax.annotate(text, xy = (0.9, 0.1), xycoords='axes fraction', ha='center', color="#33FF42", bbox=dict(boxstyle="square", fc="#5A5B5B", ec="#33FF42", lw=1))
    if len(xpredict)>0:
        trangePredict = trange[dictFigure['npredict']:]
        ax.plot(trangePredict, xpredict[trangePredict], label=r'$\text{E}\left[ X_{n+k} \left  | y_1^n \right.\right]$', color=colorcycle[2], linewidth=1.0)
        ax.axvline(trangePredict[0], 0, 1, color='k', linewidth=1, linestyle='dashed')
        if not dictFigure['without2sigma']:
            miniStd = xpredict[trangePredict]-2.*np.sqrt(sigma2predict[trangePredict])
            maxiStd = xpredict[trangePredict]+2.*np.sqrt(sigma2predict[trangePredict])
            ax.fill_between(trangePredict, miniStd, maxiStd, alpha=0.2, color=colorcycle[2], linewidth=0.5, label=r'$\pm 2 \sigma, \sigma^2=\text{Var}\left[ X_{n+k} \left  | y_1^n \right.\right]$')
        if dictFigure['msepredict'] != None:
            text = 'MSE predict='+'{}'.format(round(dictFigure['msepredict'], 3))
            ax.annotate(text, xy = (0.9, 1.0), xycoords='axes fraction', ha='center', color="#33FF42", bbox=dict(boxstyle="square", fc="#5A5B5B", ec="#33FF42", lw=1))

    ax.set_xlim([trange[0], trange[-1]])
    ax.legend()
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    fig.suptitle(dictFigure['title'], fontsize='xx-large')
    if not dictFigure['save']:
        plt.show()
    else:
        fullnamefig = os.path.join(dictFigure['plot_dir'], dictFigure['filename'])
        plt.savefig(fullnamefig, bbox_inches='tight', dpi=dpi, facecolor=facecolor)

def PlotXY(tab, dictFigure):

    nbsample, nbcols = tab.shape
    
    x             = tab[:, 0]
    y             = tab[:, 1]
    xfilter       = []
    sigma2filter  = []
    xpredict      = []
    sigma2predict = []
    if nbcols >= 4: # alors il y a filtrage
        xfilter       = tab[:, 2]
        sigma2filter  = tab[:, 3]
    if nbcols >= 6 :# alors il y a prediction
        xpredict      = tab[:, 4]
        sigma2predict = tab[:, 5]

    trange = dictFigure['tWindow']
    fig, ax = plt.subplots(2, 1, figsize=(6,4), facecolor=facecolor, sharex=True)
    ax[0].plot(trange, y[trange], label='Simulated y', color='g', linewidth=1.0)
    ax[1].plot(trange, x[trange],       label='Simulated x', linewidth=1.0)
    if len(xfilter)>0:
        ax[1].plot(trange, xfilter[trange], label='Filtered x',  linewidth=1.0)
        if not dictFigure['without2sigma']:
            miniStd = xfilter[trange]-2.*np.sqrt(sigma2filter[trange])
            maxiStd = xfilter[trange]+2.*np.sqrt(sigma2filter[trange])
            ax[1].fill_between(trange, miniStd, maxiStd, alpha=0.2, color='orange', linewidth=0.5, label=r'$\pm 2 \sigma$')
        if dictFigure['msefilter'] != None:
            text = 'MSE filter='+'{}'.format(round(dictFigure['msefilter'], 3))
            ax[1].annotate(text, xy = (0.9, 0.1), xycoords='axes fraction', ha='center', color="#33FF42", bbox=dict(boxstyle="square", fc="#5A5B5B", ec="#33FF42", lw=1))
    if len(xpredict)>0:
        trangePredict = trange[dictFigure['npredict']:]
        ax[1].plot(trangePredict, xpredict[trangePredict], label='Predicted x',  linewidth=1.0)
        if not dictFigure['without2sigma']:
            miniStd = xpredict[trangePredict]-2.*np.sqrt(sigma2predict[trangePredict])
            maxiStd = xpredict[trangePredict]+2.*np.sqrt(sigma2predict[trangePredict])
            ax[1].fill_between(trangePredict, miniStd, maxiStd, alpha=0.2, color='green', linewidth=0.5, label=r'$\pm 2 \sigma$')
        if dictFigure['msepredict'] != None:
            text = 'MSE predict='+'{}'.format(round(dictFigure['msepredict'], 3))
            ax[1].annotate(text, xy = (0.9, 1.0), xycoords='axes fraction', ha='center', color="#33FF42", bbox=dict(boxstyle="square", fc="#5A5B5B", ec="#33FF42", lw=1))

    ax[0].set_xlim([trange[0], trange[-1]])
    ax[1].set_xlim([trange[0], trange[-1]])
    ax[0].legend()
    ax[1].legend()
    ax[1].xaxis.set_major_locator(MaxNLocator(integer=True))
    fig.suptitle(dictFigure['title'], fontsize='xx-large')
    if not dictFigure['save']:
        plt.show()
    else:
        fullnamefig = os.path.join(dictFigure['plot_dir'], dictFigure['filename'])
        plt.savefig(fullnamefig, bbox_inches='tight', dpi=dpi, facecolor=facecolor)


if __name__ == '__main__':
    
    # python prg/PGKalman1D_mean0_var1.py --nbsamples 100 --saveFigures --without2sigma  --verbose 2
    # python prg/PGKalman1D_mean0_var1.py --nbsamples 100 --saveFigures  --verbose 0 --nbExp 500

    #-------------------------- PARSER d'OTPION -----------------------#
    parser = argparse.ArgumentParser(description='Pariwise Gaussion Kalman Filter - 1D, mean 0, var 1.')
    addParseToParser(parser, ['repobase', 'nbsamples', 'saveFigures', 'without2sigma', 'nbExp'])
    args   = parser.parse_args()

    racine        = ''
    repobase      = args.repobase
    nbsamples     = args.nbsamples
    saveFigures   = args.saveFigures
    without2sigma = args.without2sigma
    nbExp         = args.nbExp
    verbose       = args.verbose
    plot          = args.plot
    if verbose>1 : print('args=', args)
    plot = True
    if nbExp>1: plot = False

    t        = range(0, nbsamples)
    npredict = nbsamples-10 #nbsamples-nbsamples+10 #int(nbsamples/2)
    print('nbsamples=', nbsamples)
    print('npredict =', npredict)
    print('nbExp    =', nbExp)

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
    for exp in range(nbExp):
        if verbose>0: print('Exp #'+str(exp+1)+'/'+str(nbExp))
        
        # Objet réunissant tous les calculs sur un PGKalman 1D de moyenne 0 et variance 1
        aPGKalman1D_mean0_var1 = PGKalman1D_mean0_var1(racine, repobase, saveFigures, verbose)

        ################################################################################################
        # Filtering/predicting of data according to the model
        ################################################################################################
        
        # 1. Model definition (set the parameters)
        Param_PGK_PMM = Param_PGKalman1D_mean0_var1(a=a, b=b, c=c, d=d, e=e)
        
        # 2. Simulation of data according to the model
        generatorSimul = aPGKalman1D_mean0_var1.simulg(nbsamples, paramPGKSimul=Param_PGK_PMM)
        # for x, y in generatorSimul:
        #     print('x simul=', x, ', y simul=', y)
        tab = np.array([list(ele) for ele in list(generatorSimul)])
        if plot:
            dictFigure = {
                'title'        : 'PKM simulation ',
                'filename'     : f'SimulPKM_{nbsamples}.png',
                'tWindow'      : t, # don't change this
                'without2sigma' : without2sigma,
                'plot_dir'     : aPGKalman1D_mean0_var1.plot_dir,
                'save'         : saveFigures,
                'msefilter'    : None,
                'msepredict'   : None,
                'npredict'     : None}
            PlotX(tab, dictFigure)
        
        # 3. Simulation and filtering of data according to the model
        generatorFilter_PMM = aPGKalman1D_mean0_var1.filterg(nbsamples, paramPGKSimul=Param_PGK_PMM, paramPGKFilter=Param_PGK_PMM)
        # for xsimul, ysimul, xfilter, sigma2filter in generatorFilter_PMM:
        #     print('x simul=', xsimul, ', y simul=', ysimul, ', xfilter=', xfilter, ', sigma2filter=', sigma2filter)
        tab = np.array([list(ele) for ele in list(generatorFilter_PMM)])
        list_mseFilter_PMM.append((np.square(tab[:, 2]-tab[:, 0])).mean())
        if verbose>0: print('  mse filter PMM = ', list_mseFilter_PMM[-1])
        if plot:
            dictFigure = {
                'title'        : 'PKM simulation ; PKM filtering',
                'filename'     : f'SimulPKM_RestorePKM_{nbsamples}.png',
                'tWindow'      : t, # don't change this
                'without2sigma' : without2sigma,
                'plot_dir'     : aPGKalman1D_mean0_var1.plot_dir,
                'save'         : saveFigures,
                'msefilter'    : list_mseFilter_PMM[-1],
                'msepredict'   : None,
                'npredict'     : None}
            PlotX(tab, dictFigure)

        # 4. Simulation, filtering and prediction of data according to the model
        generatorPrediction_PMM = aPGKalman1D_mean0_var1.predictg(nbsamples, npredict, paramPGKSimul=Param_PGK_PMM, paramPGKFilter=Param_PGK_PMM, paramPGKPredict=Param_PGK_PMM)
        # for xsimul, ysimul, xfilter, sigma2filter, xpredict, sigma2predict in generatorPrediction_PMM:
        #     print('x simul=', xsimul, ', y simul=', ysimul, 'xfilter=', xfilter, ', sigma2filter=', sigma2filter, ', xpredict=', xpredict, ', sigma2predict=', sigma2predict)
        tab = np.array([list(ele) for ele in list(generatorPrediction_PMM)])
        list_msePredict_PMM.append((np.square(tab[npredict:, 4]-tab[npredict:, 0])).mean()) # on ne calcule l'erreur de prédiction que sur la partie prédite
        if verbose>0: print('  mse predict PMM = ', list_msePredict_PMM[-1])
        if plot:
            dictFigure = {
                'title'        : 'PKM simulation ; PKM filtering ; PKM prediction',
                'filename'     : f'SimulPKM_FilterPKM_PredictPKM_{nbsamples}.png',
                'tWindow'      : t, # don't change this
                'without2sigma' : without2sigma,
                'plot_dir'     : aPGKalman1D_mean0_var1.plot_dir,
                'save'         : saveFigures,
                'msefilter'    : None,
                'msepredict'   : list_msePredict_PMM[-1],
                'npredict'     : npredict}
            PlotX(tab, dictFigure)
        
        ################################################################################################
        # Filtering/predicting of data according to the degenrate HMC model
        ################################################################################################
        
        # 1. Model definition (set the parameters)
        Param_PGK_HMM = Param_PGKalman1D_mean0_var1(a=a, b=b, c=a*b*b, d=a*b, e=a*b)

        # 2. Simulation of data according to the model
        # déja fait précemment
        
        # 3. Simulation and filtering of data according to the model
        generatorFilter_HMM = aPGKalman1D_mean0_var1.filterg(nbsamples, paramPGKSimul=Param_PGK_PMM, paramPGKFilter=Param_PGK_HMM)
        # for xsimul, ysimul, xfilter, sigma2filter in generatorFilter_HMM:
        #     print('x simul=', xsimul, ', y simul=', ysimul, ', xfilter=', xfilter, ', sigma2filter=', sigma2filter)
        tab = np.array([list(ele) for ele in list(generatorFilter_HMM)])
        list_mseFilter_HMM.append((np.square(tab[:, 2]-tab[:, 0])).mean())
        if verbose>0: print('  mse filter HMM = ', list_mseFilter_HMM[-1])
        if plot:
            dictFigure = {
                'title'        : 'PKM simulation ; CKM filtering',
                'filename'     : f'SimulPKM_RestoreCKM_{nbsamples}.png',
                'tWindow'      : t, # don't change this
                'without2sigma' : without2sigma,
                'plot_dir'     : aPGKalman1D_mean0_var1.plot_dir,
                'save'         : saveFigures,
                'msefilter'    : list_mseFilter_HMM[-1],
                'msepredict'   : None,
                'npredict'     : None}
            PlotX(tab, dictFigure)

        # 4. Simulation, filtering and prediction of data according to the model
        generatorPrediction_HMM = aPGKalman1D_mean0_var1.predictg(nbsamples, npredict, paramPGKSimul=Param_PGK_PMM, paramPGKFilter=Param_PGK_HMM, paramPGKPredict=Param_PGK_HMM)
        # for xsimul, ysimul, xfilter, sigma2filter, xpredict, sigma2predict in generatorPrediction_HMM:
        #     print('x simul=', xsimul, ', y simul=', ysimul, 'xfilter=', xfilter, ', sigma2filter=', sigma2filter, ', xpredict=', xpredict, ', sigma2predict=', sigma2predict)
        tab = np.array([list(ele) for ele in list(generatorPrediction_HMM)])
        list_msePredict_HMM.append((np.square(tab[npredict:, 4]-tab[npredict:, 0])).mean()) # on ne calcule l'erreur de prédiction que sur la partie prédite
        if verbose>0: print('  mse predict HMM = ', list_msePredict_HMM[-1])
        if plot:
            dictFigure = {
                'title'        : 'PKM simulation ; CKM filtering ; CKM prediction',
                'filename'     : f'SimulPKM_FilterCKM_PredictCKM_{nbsamples}.png',
                'tWindow'      : t, # don't change this
                'without2sigma' : without2sigma,
                'plot_dir'     : aPGKalman1D_mean0_var1.plot_dir,
                'save'         : saveFigures,
                'msefilter'    : None,
                'msepredict'   : list_msePredict_HMM[-1],
                'npredict'     : npredict}
            PlotX(tab, dictFigure)
    
    if not plot:
        print('mean mseFilter_PMM  = ', np.mean(list_mseFilter_PMM ))
        print('mean msePredict_PMM = ', np.mean(list_msePredict_PMM))
        print('mean mseFilter_HMM  = ', np.mean(list_mseFilter_HMM ))
        print('mean msePredict_HMM = ', np.mean(list_msePredict_HMM))
    
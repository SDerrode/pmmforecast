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

from settings.plot_settings import *
from settings.constantes    import *

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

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

    def filterg(self, nbsamples: int, paramPGKSimul: Param_PGKalman1D_mean0_var1, paramPGKFilter: Param_PGKalman1D_mean0_var1) -> tuple[float, float, float, float]:
        # depuis la page 5 du papier http://www-public.int-evry.fr/~pieczyn/A61.pdf
        generatorSimul = self.simulg(nbsamples, paramPGKSimul)
        # the first
        xnp1, ynp1     = next(generatorSimul)
        xfilternp1     = paramPGKFilter.get_Mu0()[0]
        sigma2filternp1 = paramPGKFilter.get_Gamma0()[0, 0]
        # print('xfilternp1=', xfilternp1)
        # print('sigma2filternp1=', sigma2filternp1)
        yield xfilternp1, sigma2filternp1, xnp1, ynp1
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
            yield xfilternp1, sigma2filternp1, xnp1, ynp1

def PlotX(t, x, xfilter, sigma2filter, y, dictFigure):
    trange = dictFigure['tWindow']
    fig, ax = plt.subplots(2, 1, figsize=(6,4), facecolor=facecolor, sharex=True)
    ax[0].plot(trange, y[trange], label='Simulated y', color='g', linewidth=1.0)
    ax[0].set_xlim([trange[0], trange[-1]])
    ax[0].legend()
    ax[1].plot(trange, x[trange],       label='Simulated x', linewidth=1.0)
    ax[1].plot(trange, xfilter[trange], label='Filtered x',  linewidth=1.0)
    if not dictFigure['withou2sigma']:
        miniStd = xfilter[trange]-2.*np.sqrt(sigma2filter[trange])
        maxiStd = xfilter[trange]+2.*np.sqrt(sigma2filter[trange])
        ax[1].fill_between(trange, miniStd, maxiStd, alpha=0.2, color='orange', linewidth=0.5, label=r'$\pm 2 \sigma$')
    text = 'MSE='+'{}'.format(round(dictFigure['mse'],3))
    ax[1].annotate(text, xy = (0.9, 0.1), xycoords='axes fraction', ha='center', color="#33FF42", bbox=dict(boxstyle="square", fc="#5A5B5B", ec="#33FF42", lw=1))
    ax[1].set_xlim([trange[0], trange[-1]])
    ax[1].legend()
    ax[1].xaxis.set_major_locator(MaxNLocator(integer=True))
    fig.suptitle(dictFigure['title'], fontsize='xx-large')
    if not dictFigure['save']:
        plt.show()
    else:
        fullnamefig = os.path.join(dictFigure['plot_dir'], dictFigure['filename'])
        plt.savefig(fullnamefig, bbox_inches='tight', dpi=dpi, facecolor=facecolor)

if __name__ == '__main__':
    
    #python prg/PGKalman1D_mean0_var1.py --nbsamples 1000 --saveFigures --withou2sigma  --verbose 2

    #-------------------------- PARSER d'OTPION -----------------------#
    parser = argparse.ArgumentParser(description='Pariwise Gaussion Kalman Filter - 1D, mean 0, var 1.')
    addParseToParser(parser, ['repobase', 'nbsamples', 'saveFigures', 'withou2sigma'])
    args  = parser.parse_args()

    racine       = ''
    repobase     = args.repobase
    nbsamples    = args.nbsamples
    saveFigures  = args.saveFigures
    withou2sigma = args.withou2sigma
    verbose      = args.verbose
    if verbose>1 : print('args=', args)
    plot         = args.plot
    
    t = range(0, nbsamples)
 
    #--------------------------- ALGORITHM ----------------------#

    # Paramètres des figures 2 et 3 du papier Escudier et al 2023
    a = 0.9
    b = -0.2
    c = a*b*b
    d = a*b
    e = a*b-0.4

    # Paramètres des figures 4 et 5 du papier Escudier et al 2023
    # a = 0.9
    # b = -0.2
    # c = a*b*b
    # d = a*b-0.2 # seule différence ici
    # e = a*b-0.4

    # Models parameters
    Param_PGK_PMM = Param_PGKalman1D_mean0_var1(a=a, b=b, c=c,     d=d,   e=e  )
    Param_PGK_HMM = Param_PGKalman1D_mean0_var1(a=a, b=b, c=a*b*b, d=a*b, e=a*b)

    # Objet réunissant tous les calculs sur un PGKalman 1D de moyenne 0 et variance 1
    aPGKalman1D_mean0_var1 = PGKalman1D_mean0_var1(racine, repobase, saveFigures, verbose)
    # Simulation of data according to the model
    # generatorSimul = aPGKalman1D_mean0_var1.simulg(nbsamples, paramPGKSimul=Param_PGK_PMM)
    # for x,y in generatorSimul:
    #     print('x simul=', x, ', y simul=', y)

    ################################################################################################
    # Filtering of data according to the model
    generatorFilter_PMM = aPGKalman1D_mean0_var1.filterg(nbsamples, paramPGKSimul=Param_PGK_PMM, paramPGKFilter=Param_PGK_PMM)
    # for xfilter, sigma2filter, x, y in generatorFilter_PMM:
    #     print('xfilter=', xfilter, ', sigma2filter=', sigma2filter, ', x=', x, ', y=', y)
    tab_PMM = np.array([list(ele) for ele in list(generatorFilter_PMM)])
    mse_PMM = (np.square(tab_PMM[:,2]-tab_PMM[:,0])).mean()
    if verbose>0: print('mse PMM = ', mse_PMM)
    dictFigure = {
        'title'        : 'PKM simulation ; PKM filtering',
        'filename'     : f'SimulPKM_RestorePKM_{nbsamples}.png',
        'tWindow'      : t, #t, range(t[-100], t[-1])
        'withou2sigma' : withou2sigma,
        'plot_dir'     : aPGKalman1D_mean0_var1.plot_dir,
        'save'         : saveFigures,
        'mse'          : mse_PMM}
    PlotX(t, tab_PMM[:,2], tab_PMM[:,0], tab_PMM[:,1], tab_PMM[:,3], dictFigure)
    
    ################################################################################################
    # Filtering of data according to the HMM degraded model
    generatorFilter_HMM = aPGKalman1D_mean0_var1.filterg(nbsamples, paramPGKSimul=Param_PGK_PMM, paramPGKFilter=Param_PGK_HMM)
    # for xfilter, sigma2filter, x, y in generatorFilter_HMM:
    #     print('xfilter=', xfilter, ', sigma2filter=', sigma2filter, ', x=', x, ', y=', y)
    tab_HMM = np.array([list(ele) for ele in list(generatorFilter_HMM)])
    mse_HMM = (np.square(tab_HMM[:,2]-tab_HMM[:,0])).mean()
    if verbose>0: print('mse HMM = ', mse_HMM)
    dictFigure = {
        'title'        : 'PKM simulation ; Classic KM filtering',
        'filename'     : f'SimulPKM_RestoreCKM_{nbsamples}.png',
        'tWindow'      : t, #t, range(t[-100], t[-1])
        'withou2sigma' : withou2sigma,
        'plot_dir'     : aPGKalman1D_mean0_var1.plot_dir,
        'save'         : saveFigures,
        'mse'          : mse_HMM}
    PlotX(t, tab_HMM[:,2], tab_HMM[:,0], tab_HMM[:,1], tab_HMM[:,3], dictFigure)
    
    # Forecasting of data according to the model
    
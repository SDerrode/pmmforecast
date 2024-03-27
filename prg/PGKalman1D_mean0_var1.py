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

import tools.read_file         as rf
from tools.Param_PGKalman1D_mean0_var1 import Param_PGKalman1D_mean0_var1


class PGKalman1D_mean0_var1:

    def __init__(self, racine: str, repobase : str, verbose: int) -> None:

        self.data_dir  = os.path.normpath(os.path.join(racine, repobase))
        self.repobase  = repobase
        self.verbose   = verbose

        self.plot_dir = rf.set_dir(self.data_dir, 'Plot')
        # print('self.data_dir=', self.data_dir)
        # print('self.plot_dir=', self.plot_dir)
        
        # On récupere le seed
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
        print('xfilternp1=', xfilternp1)
        print('sigma2filternp1=', sigma2filternp1)
        yield xfilternp1, sigma2filternp1, xnp1, ynp1
        # the following
        A13 = paramPGKFilter.get_A()[:, 0][:, np.newaxis] # orientation colonne
        A24 = paramPGKFilter.get_A()[:, 1][:, np.newaxis] # orientation colonne
        for n in range(1, nbsamples):
            xnp1, ynp1 = next(generatorSimul)
            # Parameters for Znp1 | Y1..n Gaussian law
            m = A13*xfilternp1 + A24*ynp1                                              # Eq 2.6
            S = np.dot(A13, np.dot(sigma2filternp1, A13.T)) + paramPGKFilter.get_BBt() # Eq 2.7
            # Parameters for Xnp1 | Y1..n Gaussian law
            xfilternp1      = S[0,1]/S[1,1]*(ynp1-m[1,0]) + m[0,0]                     # Eq 2.8
            sigma2filternp1 = S[0,0]-S[0,1]/S[1,1]*S[1,0]                              # Eq 2.9
            yield xfilternp1, sigma2filternp1, xnp1, ynp1

def PlotX(t, x, xfilter, sigma2filter, y):
    fig, ax = plt.subplots(2, 1, figsize=(6,4), facecolor=facecolor, sharex=True)
    ax[0].plot(t, y, label='Simulated y', color='g')
    ax[0].set_xlim([t[0], t[-1]])
    ax[0].legend()
    ax[1].plot(t, x, label='Simulated x')
    ax[1].plot(t, xfilter, label='Filtered x')
    miniStd = xfilter-2.*np.sqrt(sigma2filter)
    maxiStd = xfilter+2.*np.sqrt(sigma2filter)
    ax[1].fill_between(t, miniStd, maxiStd, alpha=0.2, color='orange', linewidth=0.5, label=r'$\pm 2 \sigma$')
    ax[1].set_xlim([t[0], t[-1]])
    ax[1].legend()
    fig.suptitle('Pairwise Kalman filtering', fontsize='xx-large')

    plt.show()

if __name__ == '__main__':

    #-------------------------- PARSER d'OTPION -----------------------#
    parser = argparse.ArgumentParser(description='Pariwise Gaussion Kalman Filter - 1D, mean 0, var 1.')
    addParseToParser(parser, ['repobase', 'nbsamples'])
    args = parser.parse_args()

    racine   = './data'
    repobase = args.repobase
    nbsamples = args.nbsamples
    verbose  = args.verbose
    if verbose>1 : print('args=', args)
    plot     = args.plot
    t = range(0, nbsamples)
 
    #--------------------------- ALGORITHM ----------------------#

    # Paramètres des figures 2 et 3
    a = 0.9
    b = -0.2
    c = a*b*b
    d = a*b
    e = a*b-0.4

    # Paramètres des figures 4 et 5
    # a = 0.9
    # b = -0.2
    # c = a*b*b
    # d = a*b-0.2 # seule différence ici
    # e = a*b-0.4

    # Model paramerters
    Param_PGK_PMM = Param_PGKalman1D_mean0_var1(a=a, b=b, c=c,     d=d,   e=e, )
    Param_PGK_HMM = Param_PGKalman1D_mean0_var1(a=a, b=b, c=a*b*b, d=a*b, e=a*b)

    # Objet réunissant tous les calculs sur un PGKalman 1D de moyenne 0 et variance 1
    aPGKalman1D_mean0_var1 = PGKalman1D_mean0_var1(racine, repobase, verbose)
    
    # Simulation of data according to the model
    generatorSimul = aPGKalman1D_mean0_var1.simulg(nbsamples, paramPGKSimul=Param_PGK_PMM)
    # for x,y in generatorSimul:
    #     print('x simul=', x, ', y simul=', y)
    
    # Filtering of data according to the model
    generatorFilter_PMM = aPGKalman1D_mean0_var1.filterg(nbsamples, paramPGKSimul=Param_PGK_PMM, paramPGKFilter=Param_PGK_PMM)
    # for xfilter, sigma2filter, x, y in generatorFilter_PMM:
    #     print('xfilter=', xfilter, ', sigma2filter=', sigma2filter, ', x=', x, ', y=', y)
    tab_PMM = np.array([list(ele) for ele in list(generatorFilter_PMM)])
    mse_PMM = (np.square(tab_PMM[:,2]-tab_PMM[:,0])).mean()
    print('mse PMM = ', mse_PMM)
    PlotX(t, tab_PMM[:,2], tab_PMM[:,0], tab_PMM[:,1], tab_PMM[:,3])
    
    # Filtering of data according to the HMM degraded model
    generatorFilter_HMM = aPGKalman1D_mean0_var1.filterg(nbsamples, paramPGKSimul=Param_PGK_PMM, paramPGKFilter=Param_PGK_HMM)
    # for xfilter, sigma2filter, x, y in generatorFilter_HMM:
    #     print('xfilter=', xfilter, ', sigma2filter=', sigma2filter, ', x=', x, ', y=', y)
    tab_HMM = np.array([list(ele) for ele in list(generatorFilter_HMM)])
    mse_HMM = (np.square(tab_HMM[:,2]-tab_HMM[:,0])).mean()
    print('mse HMM = ', mse_HMM)
    PlotX(t, tab_HMM[:,2], tab_HMM[:,0], tab_HMM[:,1], tab_HMM[:,3])
    
    # Forecasting of data according to the model
    
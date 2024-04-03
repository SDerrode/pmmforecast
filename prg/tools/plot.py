#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import numpy  as np

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from settings.plot_settings import *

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
        trangePredict = trange[dictFigure['nbpredict']:]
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
    plt.close()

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
        trangePredict = trange[dictFigure['nbpredict']:]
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
    plt.close()

if __name__ == "__main__":
    
    print('RIEN RIEN RIEN')
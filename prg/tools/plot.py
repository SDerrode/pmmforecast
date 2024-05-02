#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import numpy  as np

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from settings.plot_settings import *

def PlotInstantRatio(plot_dir, string, indStartPredict, strparam, strparamValue, PMM_PMM_PMM_tabMSEInstant, PMM_HMM_HMM_tabMSEInstant):
    
    nbExp, nbsamples = PMM_PMM_PMM_tabMSEInstant.shape

    PMM_PMM_PMM_tabMeanMSEInstant = np.mean(PMM_PMM_PMM_tabMSEInstant, axis=0)
    PMM_HMM_HMM_tabMeanMSEInstant = np.mean(PMM_HMM_HMM_tabMSEInstant, axis=0)
    ratio_PMM_HMM = [b/a for a, b in zip(PMM_PMM_PMM_tabMeanMSEInstant, PMM_HMM_HMM_tabMeanMSEInstant)]
    
    trange = range(len(PMM_PMM_PMM_tabMeanMSEInstant))
    fig, ax = plt.subplots(1, 1, figsize=(6, 2.5), facecolor=facecolor)
    ax.plot(trange, ratio_PMM_HMM, label='Ratio PMM/HMM', color='k', linewidth=0.5)
    ax.axvline(indStartPredict, 0., 1., color='m', linewidth=1, linestyle='dashed')
    # if indStartPredict<=trange[-1]:
    #     ax.annotate('k=0', xy = (indStartPredict, -0.065), ha='center', annotation_clip=False, color='m')
    ax.axhline(1.0, 0., 1., color='k', linewidth=0.5, linestyle='dashed')
    ax.set_xlim([trange[0], trange[-1]])
    
    # fill the 2 regions
    one1 = np.ones(shape=(indStartPredict+1))
    ax.fill_between(trange[0:indStartPredict+1], one1, ratio_PMM_HMM[0:indStartPredict+1], facecolor=colorcycle[2], alpha=0.2, label='filled region (filter)')
    text = np.round(np.mean(ratio_PMM_HMM[0:indStartPredict+1]-one1), 3)
    ax.annotate(text, xy = ((indStartPredict-1)/nbsamples, 0.9), xycoords='axes fraction', ha='center', color=colorcycle[2], bbox=dict(boxstyle="square", fc=colorcycle[2], alpha=0.2, ec="k", lw=1))
    one2 = np.ones(shape=(nbsamples-indStartPredict))
    ax.fill_between(trange[indStartPredict:], one2, ratio_PMM_HMM[indStartPredict:], facecolor=colorcycle[3], alpha=0.2, label='filled region (predict)')
    text = np.round(np.mean(ratio_PMM_HMM[indStartPredict:]-one2), 3)
    ax.annotate(text, xy = ((indStartPredict+2)/nbsamples, 0.9), xycoords='axes fraction', ha='center', color=colorcycle[3], bbox=dict(boxstyle="square", fc=colorcycle[3], alpha=0.2, ec="k", lw=1))

    
    ax.legend()
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    plt.subplots_adjust(top=0.85)
    plt.title('Instantaneous MSE ration between PMM and HMM', y=1.15, fontsize=BIGGER_SIZE)
    plt.suptitle(strparam+'\n'+strparamValue, fontsize=MEDIUM_SIZE)
    
    fullnamefig = os.path.join(plot_dir, string+f'_{nbsamples}_'+str(nbExp)+'.png',)
    plt.savefig(fullnamefig, bbox_inches='tight', dpi=dpi, facecolor=facecolor)
    plt.close()


def PlotInstant(plot_dir, string, indStartPredict, strparam, strparamValue, PMM_PMM_PMM_tabMSEInstant, PMM_PMM_HMM_tabMSEInstant, PMM_HMM_HMM_tabMSEInstant):
    
    nbExp, nbsamples = PMM_PMM_PMM_tabMSEInstant.shape

    PMM_PMM_PMM_tabMeanMSEInstant = np.mean(PMM_PMM_PMM_tabMSEInstant, axis=0)
    PMM_PMM_HMM_tabMeanMSEInstant = np.mean(PMM_PMM_HMM_tabMSEInstant, axis=0)
    PMM_HMM_HMM_tabMeanMSEInstant = np.mean(PMM_HMM_HMM_tabMSEInstant, axis=0)
    
    trange = range(len(PMM_PMM_PMM_tabMeanMSEInstant))
    fig, ax = plt.subplots(1, 1, figsize=(6, 2.5), facecolor=facecolor)
    
    ax.plot(trange, PMM_PMM_PMM_tabMeanMSEInstant, label='PMM simul, PMM filter, PMM predict', color=colorcycle[1], linewidth=1.0, linestyle='dashed')
    ax.plot(trange, PMM_PMM_HMM_tabMeanMSEInstant, label='PMM simul, PMM filter, HMM predict', color=colorcycle[2], linewidth=1.0, linestyle='dotted')
    ax.plot(trange, PMM_HMM_HMM_tabMeanMSEInstant, label='PMM simul, HMM filter, HMM predict', color=colorcycle[3], linewidth=1.0, linestyle='dashdot')
    ax.axvline(indStartPredict, 0., 1., color='m', linewidth=1, linestyle='dashed')
    if indStartPredict<=trange[-1]:
        ax.annotate('k=0', xy = (indStartPredict, -0.065), ha='center', annotation_clip=False, color='m')
    ax.axhline(1.0, 0., 1., color='k', linewidth=0.5, linestyle='dashed')
    
    ax.set_xlim([trange[0], trange[-1]])
    ax.set_ylim([0, 1.2])
    ax.legend()
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    plt.subplots_adjust(top=0.85)
    plt.title('Mean instantaneous MSE', y=1.15, fontsize=BIGGER_SIZE)
    plt.suptitle(strparam+'\n'+strparamValue, fontsize=MEDIUM_SIZE)
    
    fullnamefig = os.path.join(plot_dir, string+f'_{nbsamples}_'+str(nbExp)+'.png',)
    plt.savefig(fullnamefig, bbox_inches='tight', dpi=dpi, facecolor=facecolor)
    plt.close()

def PlotX(tab, dictFigure, strparam, strparamValue):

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
    ax.plot(trange, x[trange],       label='Simulated x', color=colorcycle[0], linewidth=1.0, linestyle='dashed')
    ax.axhline(0., 0, 1, color='k', linewidth=0.5, linestyle='dashed')
    if len(xfilter)>0:
        ax.plot(trange, xfilter[trange], label=r'$\text{E}\left[ X_n \left  | \mathbb{y}_1^n \right.\right]$', color=colorcycle[1], linewidth=1.0, linestyle='dotted')
        if not dictFigure['without2sigma']:
            miniStd = xfilter[trange]-2.*np.sqrt(sigma2filter[trange])
            maxiStd = xfilter[trange]+2.*np.sqrt(sigma2filter[trange])
            ax.fill_between(trange, miniStd, maxiStd, alpha=0.2, color=colorcycle[1], linewidth=0.5, label=r'$\pm 2 \sigma, \sigma^2=\text{Var}\left[ X_n \left  | \mathbb{y}_1^n \right.\right]$')
        if dictFigure['msefilter'] != None:
            text = 'MSE filter='+'{}'.format(round(dictFigure['msefilter'], 3))
            ax.annotate(text, xy = (0.9, 0.1), xycoords='axes fraction', ha='center', color="#33FF42", bbox=dict(boxstyle="square", fc="#5A5B5B", ec="#33FF42", lw=1))
    if len(xpredict)>0:
        trangePredict = trange[dictFigure['indStartPredict']:]
        ax.plot(trangePredict, xpredict[trangePredict], label=r'$\text{E}\left[ X_{n+k} \left  | \mathbb{y}_1^n \right.\right]$', color=colorcycle[2], linewidth=1.0, linestyle='dashdot')
        ax.axvline(dictFigure['indStartPredict'], 0., 1., color='m', linewidth=1, linestyle='dashed')
        if dictFigure['indStartPredict']/trange[-1]<1.:
            ax.annotate('k=0', xy = (dictFigure['indStartPredict']/trange[-1], -0.065), xycoords='axes fraction',  ha='center', annotation_clip=False, color='m')
        if not dictFigure['without2sigma']:
            miniStd = xpredict[trangePredict]-2.*np.sqrt(sigma2predict[trangePredict])
            maxiStd = xpredict[trangePredict]+2.*np.sqrt(sigma2predict[trangePredict])
            ax.fill_between(trangePredict, miniStd, maxiStd, alpha=0.2, color=colorcycle[2], linewidth=0.5, label=r'$\pm 2 \sigma, \sigma^2=\text{Var}\left[ X_{n+k} \left  | \mathbb{y}_1^n \right.\right]$')
        if dictFigure['msepredict'] != None:
            text = 'MSE predict='+'{}'.format(round(dictFigure['msepredict'], 3))
            ax.annotate(text, xy = (0.9, 1.0), xycoords='axes fraction', ha='center', color="#33FF42", bbox=dict(boxstyle="square", fc="#5A5B5B", ec="#33FF42", lw=1))

    ax.set_xlim([trange[0], trange[-1]])
    ax.legend()
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    plt.subplots_adjust(top=0.85)
    plt.title(dictFigure['title'], y=1.15, fontsize=BIGGER_SIZE)
    plt.suptitle(strparam+'\n'+strparamValue, fontsize=MEDIUM_SIZE)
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
        trangePredict = trange[dictFigure['indStartPredict']:]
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
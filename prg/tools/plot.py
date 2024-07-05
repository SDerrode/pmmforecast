#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import numpy  as np

import warnings
with warnings.catch_warnings():
    warnings.filterwarnings("ignore",category=DeprecationWarning)
    import matplotlib.pyplot as plt

from matplotlib.ticker      import MaxNLocator
from settings.plot_settings import *

class Plots:

    def __init__(self, plot, plot_dir, strparamValue, indStartPredict=10E100, with2sigma=True, nbExp=-1):

        self.plot            = plot
        self.plot_dir        = plot_dir
        self.strparamValue   = strparamValue
        self.indStartPredict = indStartPredict
        self.nbExp           = nbExp
        self.with2sigma      = with2sigma

    def __fillTwoRegions(self, ax, Tab):
        nbsamples = Tab.shape[0]
        trange    = range(nbsamples)
        
        zero1 = np.zeros(shape=(min(nbsamples, self.indStartPredict+1)))
        ax.fill_between(trange[0:self.indStartPredict+1], zero1, Tab[0:self.indStartPredict+1], facecolor=colorcycle[7], alpha=0.1)
        text = np.round(np.sum(Tab[0:self.indStartPredict+1]), 3)
        ax.annotate(text, xy = ((min(self.indStartPredict, nbsamples))-1, 0.), xycoords='data', \
            ha='right', color=colorcycle[2], bbox=dict(boxstyle="square", fc=colorcycle[2], alpha=0.1, ec="k", lw=1))
        
        if self.indStartPredict+1<=nbsamples:
            zero2 = np.zeros(shape=(nbsamples-self.indStartPredict))
            ax.fill_between(trange[self.indStartPredict:], zero2, Tab[self.indStartPredict:], facecolor=colorcycle[8], alpha=0.1)
            text = np.round(np.sum(Tab[self.indStartPredict:]), 3)
            ax.annotate(text, xy = ((min(self.indStartPredict, nbsamples))+1, 0.), xycoords='data', \
                ha='left', color=colorcycle[3], bbox=dict(boxstyle="square", fc=colorcycle[3], alpha=0.1, ec="k", lw=1))

    def __drawNum(self, ax, listefichiers, mean_numerical_str, std_numerical_str=None, color=0):

        maxinum = 0
        for i, filename in enumerate(listefichiers):
            nbExp   = int(os.path.splitext(filename)[0].split('_')[-1])
            f       = open(filename, 'rb')
            npzfile = np.load(f)
            mean_numerical = npzfile[mean_numerical_str]
            if std_numerical_str!=None:
                std_numerical  = npzfile[std_numerical_str]
            maxinum = max(maxinum, max(mean_numerical))
            trange  = range(mean_numerical.shape[0])
            ax.plot(trange, mean_numerical,  label='Numerical - '+str(nbExp)+' Exp',  color=colorcycle[color], linewidth=1, linestyle='dashed')
            if std_numerical_str!=None and self.with2sigma:
                miniStd = mean_numerical[trange]-2.*std_numerical[trange]
                maxiStd = mean_numerical[trange]+2.*std_numerical[trange]
                ax.fill_between(trange, miniStd, maxiStd, alpha=0.1, color=colorcycle[color], linewidth=0.5, label=r'$\pm 2 \sigma$')

            f.close()
        return maxinum

    def __openFigure(self, nbsamples):
        trange  = range(0, nbsamples)
        fig, ax = plt.subplots(1, 1, figsize=(6, 2.5), facecolor=facecolor)
        ax.set_xlim([trange[0], trange[-1]])
        return nbsamples, trange, ax

    def __closeFigure(self, ax, title, fullnamefig):
        ax.legend()
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        plt.subplots_adjust(top=0.85)
        plt.title(title, y=1.15, fontsize=BIGGER_SIZE)
        plt.suptitle('Original model: '+self.strparamValue, fontsize=MEDIUM_SIZE)
        plt.savefig(fullnamefig, bbox_inches='tight', dpi=dpi, facecolor=facecolor)
        plt.close()

    def __plotk0line(self, ax, trange, nbsamples):
        ax.axvline(self.indStartPredict, 0., 1., color='m', linewidth=1, linestyle='dashed')
        if self.indStartPredict<=trange[-1]:
            ax.annotate('k=0', xy = (self.indStartPredict/nbsamples, -0.03), xycoords = 'axes fraction', \
                          ha='center', va='center', annotation_clip=False, color='m')

    def PlotInstant_ThMSE(self, string, mean_numerical, std_numerical, thMSE, listefichiers, color):
        if not self.plot: return

        # open figure
        nbsamples, trange, ax = self.__openFigure(thMSE.shape[0])

        # Dessin des approx numériques en fonction du nombre d'expériences pour calculer la moyenne
        maxinum = self.__drawNum(ax, listefichiers, mean_numerical, std_numerical, color)
        # ax.set_ylim([-0.1, max(maxinum, max(thMSE))])
        # ax.set_ylim([0.95, max(maxinum, max(thMSE))])

        # Dessin du théorique
        ax.plot(trange, thMSE,  label='Theoretical', linewidth=1, alpha=0.2, color=colorcycle[color])
        ax.axhline(1., 0, 1, color='k', linewidth=0.5, linestyle='dashed')
        self.__plotk0line(ax, trange, nbsamples)

        # fill the 2 regions
        self.__fillTwoRegions(ax, thMSE)

        # close figure
        title       = 'Computation of theoretical MSE for ' + string.split('_')[1]+'\nComparison with numerical estimation'
        fullnamefig = os.path.join(self.plot_dir, string+f'_{nbsamples}_{self.indStartPredict}.png')
        self.__closeFigure(ax, title, fullnamefig)

    def PlotInstantDiff_ThMSE(self, string, strdata, diffTh_PMM_HMM, listefichiers=[]):
        if not self.plot: return

        # open figure
        nbsamples, trange, ax = self.__openFigure(diffTh_PMM_HMM.shape[0])

        # Dessin des approx numériques en fonction du nombre d'expériences pour calculer la moyenne
        maxinum = self.__drawNum(ax, listefichiers, strdata)

        # Dessin du théorique
        ax.plot(trange, diffTh_PMM_HMM,  label='Theoretical',  color='k', linewidth=1,  alpha=0.2)
        self.__plotk0line(ax, trange, nbsamples)

        # fill the 2 regions
        self.__fillTwoRegions(ax, diffTh_PMM_HMM)

        # close figure
        title       = r'Computation of $E\left[ \left|\left| E_{\text{PMM}}\left[X_{n+k} \left| Y_1^n\right.\right] - E_{\text{HMM}}\left[X_{n+k} \left| Y_1^n\right. \right]\right|\right|^2\right]$'+'\nComparison with numerical estimation'
        fullnamefig = os.path.join(self.plot_dir, string+f'_{nbsamples}_{self.indStartPredict}.png')
        self.__closeFigure(ax, title, fullnamefig)

    def PlotInstantDiff_NumMSE(self, string, tabInstantDiffMSE):
        if not self.plot: return

        # open figure
        nbsamples, trange, ax = self.__openFigure(tabInstantDiffMSE.shape[0])
        
        # draws
        ax.plot(trange, tabInstantDiffMSE, label='Diff MSE HMM-PMM', color='k', linewidth=1, linestyle='dashed')
        self.__plotk0line(ax, trange, nbsamples)
        
        # close figure
        title       = 'Empirical MSE Difference between PMM and HMM'
        fullnamefig = os.path.join(self.plot_dir, string+f'_{nbsamples}_{self.indStartPredict}_'+str(self.nbExp)+'.png')
        self.__closeFigure(ax, title, fullnamefig)


    def PlotInstant_NumMSE(self, string, PMM_tabMeanMSEInstant, PMM_tabStdMSEInstant, HMM_tabMeanMSEInstant, HMM_tabStdMSEInstant):
        if not self.plot: return
        
        # open figure
        nbsamples, trange, ax = self.__openFigure(PMM_tabMeanMSEInstant.shape[0])
        # ax.set_ylim([0, max(max(PMM_tabMeanMSEInstant), max(HMM_tabMeanMSEInstant))])
        
        # draws
        ax.plot(trange, HMM_tabMeanMSEInstant, label='PMM simul, HMM filter and predict', color=colorcycle[2], linewidth=1.0, linestyle='dashdot')
        if self.with2sigma:
            miniStd = HMM_tabMeanMSEInstant[trange]-2.*HMM_tabStdMSEInstant
            maxiStd = HMM_tabMeanMSEInstant[trange]+2.*HMM_tabStdMSEInstant
            ax.fill_between(trange, miniStd, maxiStd, alpha=0.1, color=colorcycle[2], linewidth=0.5, label=r'$\pm 2 \sigma$')
        
        ax.plot(trange, PMM_tabMeanMSEInstant, label='PMM simul, filter and predict', color=colorcycle[1], linewidth=1.0, linestyle='dashed')
        if self.with2sigma:
            miniStd = PMM_tabMeanMSEInstant[trange]-2.*PMM_tabStdMSEInstant
            maxiStd = PMM_tabMeanMSEInstant[trange]+2.*PMM_tabStdMSEInstant
            ax.fill_between(trange, miniStd, maxiStd, alpha=0.1, color=colorcycle[1], linewidth=0.5, label=r'$\pm 2 \sigma$')
            
        # ax.axhline(1., 0, 1, color='k', linewidth=1, linestyle='dashed')
        self.__plotk0line(ax, trange, nbsamples)

        # close figure
        title       = f'Mean instantaneous MSE - nb Exp {self.nbExp}'
        fullnamefig = os.path.join(self.plot_dir, string+f'_{nbsamples}_{self.indStartPredict}_'+str(self.nbExp)+'.png')
        self.__closeFigure(ax, title, fullnamefig)

    def PlotX(self, filename, titleFigure, tabFilterPredict, msefilter, msepredict):
        if not self.plot: return

        x        = tabFilterPredict[:, 0]
        y        = tabFilterPredict[:, 1]
        Esp      = tabFilterPredict[:, 2]
        sigma2XX = tabFilterPredict[:, 3]
        # sigma2XY = tabFilterPredict[:, 4]
        # sigma2YY = tabFilterPredict[:, 5]

        # open figure
        nbsamples, trange, ax = self.__openFigure(tabFilterPredict.shape[0])
        
        ax.plot(trange, x[trange], label='Simulated x', color=colorcycle[0], linewidth=1.0, linestyle='dashed')
        ax.axhline(0., 0, 1, color='k', linewidth=0.5, linestyle='dashed')
        self.__plotk0line(ax, trange, nbsamples)
        
        trangeFilter = range(0, min(self.indStartPredict+1, nbsamples))
        ax.plot(trangeFilter, Esp[trangeFilter], label=r'$\text{E}\left[ X_n \left  | \mathbf{y}_1^n \right.\right]$', color=colorcycle[1], linewidth=1.0, linestyle='dotted')
        if self.with2sigma:
            miniStd = Esp[trangeFilter]-2.*np.sqrt(sigma2XX[trangeFilter])
            maxiStd = Esp[trangeFilter]+2.*np.sqrt(sigma2XX[trangeFilter])
            ax.fill_between(trangeFilter, miniStd, maxiStd, alpha=0.1, color=colorcycle[1], linewidth=0.5, label=r'$\pm 2 \sigma, \sigma^2=\text{Var}\left[ X_n \left  | \mathbf{y}_1^n \right.\right]$')
        if msefilter != None:
            text = 'MSE filter='+'{}'.format(round(msefilter, 3))
            ax.annotate(text, xy = (0.9, 0.1), xycoords='axes fraction', ha='center', color="#33FF42", bbox=dict(boxstyle="square", fc="#5A5B5B", ec="#33FF42", lw=1))
        
        if self.indStartPredict<=trange[-1]:
            trangePredict = range(min(self.indStartPredict+1, nbsamples)-1, nbsamples)
            ax.plot(trangePredict, Esp[trangePredict], label=r'$\text{E}\left[ X_{n+k} \left  | \mathbf{y}_1^n \right.\right]$', color=colorcycle[2], linewidth=1.0, linestyle='dashdot')
            text = 'MSE predict='+'{}'.format(round(msepredict, 3))
            ax.annotate(text, xy = (0.9, 1.0), xycoords='axes fraction', ha='center', color="#33FF42", bbox=dict(boxstyle="square", fc="#5A5B5B", ec="#33FF42", lw=1))
            if self.with2sigma:
                miniStd = Esp[trangePredict]-2.*np.sqrt(sigma2XX[trangePredict])
                maxiStd = Esp[trangePredict]+2.*np.sqrt(sigma2XX[trangePredict])
                ax.fill_between(trangePredict, miniStd, maxiStd, alpha=0.1, color=colorcycle[2], linewidth=0.5, label=r'$\pm 2 \sigma, \sigma^2=\text{Var}\left[ X_{n+k} \left  | \mathbf{y}_1^n \right.\right]$')
            
        # close figure
        fullnamefig = os.path.join(self.plot_dir, filename)
        self.__closeFigure(ax, titleFigure, fullnamefig)


if __name__ == "__main__":
    
    print('RIEN RIEN RIEN')
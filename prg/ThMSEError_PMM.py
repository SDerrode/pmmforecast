#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
from glob import glob
from itertools import product

import typing
import argparse
import pickle
import lzma
import operator

from tqdm import tqdm
import concurrent.futures

import pprint
pp = pprint.PrettyPrinter()

import numpy  as np

import tools.read_file as rf
from   PMM_Filter1D    import PMM_Filter_1D
from   PMM_Predict1D   import PMM_Predict_1D, checkNum_PMM_HMM
from   tools.Param_PMM import Param_PMM, checkTh_PMM_HMM
from   settings.parser import *
from   tools.plot      import *

class ThMSE_PMM_Gamma:

    def __init__(self, paramPMM:Param_PMM, nbsamples:int, indStartPredict:int) -> None:

        self.nbsamples       = nbsamples
        self.paramPMM        = paramPMM
        self.indStartPredict = indStartPredict
        
        ######################################
        # Pour la partie filtrage
        self.__A       = paramPMM.get_A()
        self.__BBt     = paramPMM.get_BBt()
        self.__b       = paramPMM.get_b()
        self.__alpha_1 = self.__A[0, 0]
        self.__alpha_2 = self.__A[0, 1]
        self.__alpha_3 = self.__A[1, 0]
        self.__alpha_4 = self.__A[1, 1]
        self.__beta_2  = self.__BBt[1, 0]
        self.__beta_3  = self.__BBt[1, 1]
        
        ######################################@
        # Pour la partie prediction
        # generateur puissance de A (prediction)
        self.__generatorPowA = self.paramPMM.powerAg(self.nbsamples-self.indStartPredict-1)
        
    def computeGammann(self, generatorVarFilter): # EQUATION #19
        VARfilternm1, _ = next(generatorVarFilter)
        # A = self.__alpha_3*self.__alpha_3*VARfilternm1+self.__beta_3
        # if A == 0:
        #     print(self.__alpha_3)
        #     print(VARfilternm1)
        #     print(self.__beta_3)
        return (self.__alpha_1*self.__alpha_3*VARfilternm1+self.__beta_2) / (self.__alpha_3*self.__alpha_3*VARfilternm1+self.__beta_3)

    def computeGammannm1(self, gamma_n_n, gamma_nm1_nm1): # EQUATION #20
        return (self.__alpha_1-self.__alpha_3*gamma_n_n)*gamma_nm1_nm1+self.__alpha_2-self.__alpha_4*gamma_n_n

    def computeGammain(self, gamma_n_n, gamma_i_nm1): # EQUATION #21
        return (self.__alpha_1-self.__alpha_3*gamma_n_n)*gamma_i_nm1

    def computeGammannpk(self, gamma_n_n, Ak): # EQUATION #23
        return Ak[0, 0] * gamma_n_n + Ak[0, 1]

    def computeGammainpk(self, gamma_i_n, Ak): # EQUATION #24
        return Ak[0, 0] * gamma_i_n

    def computeGamma(self):

        # Objet réunissant tous les calculs filtre sur un PMM 1D de moyenne 0 et variance 1
        aPMM_Filter_1D    = PMM_Filter_1D()
        # generateur pour la variance sur la partie filtrage V[X_{n-1} | Y_0^{n-1}]
        generatorVarFilter = aPMM_Filter_1D.VARfilterg(self.paramPMM, min(self.nbsamples, self.indStartPredict+1)-1)

        tabGamma = np.zeros(shape=(min(self.nbsamples, self.indStartPredict+1), self.nbsamples))

        for colonne in range(0, min(self.nbsamples, self.indStartPredict+1)):
            if colonne == 0:
                ligne = colonne
                tabGamma[ligne, colonne] = self.__b # EQUATION #18
            else:
                ligne = colonne
                tabGamma[ligne, colonne] = self.computeGammann(generatorVarFilter) # EQUATION #19
                ligne = colonne-1
                tabGamma[ligne, colonne] = self.computeGammannm1(tabGamma[colonne, colonne], tabGamma[ligne, colonne-1])  # EQUATION #20
                for ligne in range(colonne-2, -1, -1):
                    tabGamma[ligne, colonne] = self.computeGammain(tabGamma[colonne, colonne], tabGamma[ligne, colonne-1]) # EQUATION #21
        for colonne in range(min(self.nbsamples, self.indStartPredict+1), self.nbsamples):
            Ak    = next(self.__generatorPowA)
            ligne = self.indStartPredict
            tabGamma[ligne, colonne] = self.computeGammannpk(tabGamma[ligne, self.indStartPredict], Ak)     # EQUATION 23
            for ligne in range(self.indStartPredict-1, -1, -1):
                tabGamma[ligne, colonne] = self.computeGammainpk(tabGamma[ligne, self.indStartPredict], Ak) # EQUATION 24

        return tabGamma

    def computeInstantMSE(self, tabDiffGamma):
        diffTh_PMM_HMM = np.zeros(shape=(self.nbsamples))

        ############ Partie Filtrage
        for colonne in range(0, min(self.nbsamples, self.indStartPredict+1)):
            sumcolonne = 0
            for i in range(0, colonne+1):
                for j in range(0, colonne+1):
                    if i == j:
                        Espij = 1.
                    else:
                        Apowij = np.linalg.matrix_power(self.__A, abs(i-j))
                        Espij  = self.__b*Apowij[1, 0] + Apowij[1, 1]
                    sumcolonne += tabDiffGamma[i, colonne]*tabDiffGamma[j, colonne] * Espij

            diffTh_PMM_HMM[colonne] = sumcolonne

        ############ Partie Prédiction
        for colonne in range(min(self.nbsamples, self.indStartPredict+1), self.nbsamples):
                
            sumcolonne = 0
            for i in range(0, self.indStartPredict+1):
                for j in range(0, self.indStartPredict+1):
                    if i == j:
                        Espij = 1.
                    else:
                        Apowij = np.linalg.matrix_power(self.__A, abs(i-j))
                        Espij  = self.__b*Apowij[1, 0] + Apowij[1, 1]
                    sumcolonne += tabDiffGamma[i, colonne]*tabDiffGamma[j, colonne] * Espij

            diffTh_PMM_HMM[colonne] = sumcolonne

        return diffTh_PMM_HMM

    def compute_ThMSE_ForPMM(self):

        # tableau recevant le résultat des calculs
        thMSE_forPMM = np.zeros(shape=(self.nbsamples))

        ############ Partie Filtrage
        # Filtre et générateur de Variance
        aPMM_Filter_1D     = PMM_Filter_1D()
        generatorVarFilter = aPMM_Filter_1D.VARfilterg(self.paramPMM, min(self.nbsamples, self.indStartPredict+1)+1)

        for colonne in range(0, min(self.nbsamples, self.indStartPredict+1)):
            VARfilternp1, _       = next(generatorVarFilter)
            thMSE_forPMM[colonne] = VARfilternp1

        ############ Partie Prédiction
        if self.indStartPredict+1 < self.nbsamples:
            _, Snp1 = next(generatorVarFilter)
            thMSE_forPMM[self.indStartPredict+1] = Snp1[0, 0]
            # Prédicteur et générateur de Variance
            aPMM_Predict_1D     = PMM_Predict_1D()
            generatorVARPredict = aPMM_Predict_1D.VARpredictg(self.nbsamples-(self.indStartPredict+1)-1, self.paramPMM, Snp1)
            for colonne in range(self.indStartPredict+2, self.nbsamples):
                thMSE_forPMM[colonne] = next(generatorVARPredict)

        return thMSE_forPMM


def oneExperiment(aParam_PMM, aParam_HMM, nbsamples, indStartPredict, seuilPredict, data_dir, aPlot):

    ###################################################
    # Calcul coeff Gamma pour PMM et HMM
    ###################################################

    # Calcul des coefficients gamma pour un HMM
    aThMSE_HMM_HMM_Gamma = ThMSE_PMM_Gamma(aParam_HMM, nbsamples, indStartPredict)
    tabGamma_HMM_HMM     = aThMSE_HMM_HMM_Gamma.computeGamma()

    # Calcul des coefficients gamma pour un PMM
    aThMSE_PMM_PMM_Gamma = ThMSE_PMM_Gamma(aParam_PMM, nbsamples, indStartPredict)
    tabGamma_PMM_PMM     = aThMSE_PMM_PMM_Gamma.computeGamma()

    ###################################################
    # Calcul Diff MSE Th et comparaison avec les résultats Num s'ils existent
    ###################################################

    # Calcul de la diff entre les MSE th à partir de la diff des 2 tableaux gamma
    diffTh_PMM_HMM = aThMSE_PMM_PMM_Gamma.computeInstantMSE(tabGamma_PMM_PMM - tabGamma_HMM_HMM)
    thMSE_forPMM   = aThMSE_PMM_PMM_Gamma.compute_ThMSE_ForPMM()
    thMSE_forHMM   = thMSE_forPMM + diffTh_PMM_HMM

    # Calcul des caractéristiques de prédiction
    surfThFilter  = np.sum(diffTh_PMM_HMM[0:min(indStartPredict+1, nbsamples)])
    surfThPredict = np.sum(diffTh_PMM_HMM[min(indStartPredict+1, nbsamples)-1:])
    # recherche de l'indice qui franchit le seuil
    indSeuil = -1
    for colonne in range(min(nbsamples, indStartPredict+1), nbsamples):
        if diffTh_PMM_HMM[colonne]<seuilPredict :
            indSeuil = colonne-min(nbsamples, indStartPredict+1)
            break
    
    lastThFilterPMM  = thMSE_forPMM[min(indStartPredict+1, nbsamples)-1]
    lastThPredictPMM = thMSE_forPMM[-1]
    lastThFilterHMM  = thMSE_forHMM[min(indStartPredict+1, nbsamples)-1]
    lastThPredictHMM = thMSE_forHMM[-1]

    # si le dernier filtré est plus grand que le premier prédit....
    picPMM = False
    if min(indStartPredict+1, nbsamples)<nbsamples:
        if thMSE_forPMM[min(indStartPredict+1, nbsamples)-1]>thMSE_forPMM[min(indStartPredict+1, nbsamples)]:
            # print(thMSE_forPMM[min(indStartPredict+1, nbsamples)-1])
            # print(thMSE_forPMM[min(indStartPredict+1, nbsamples)])
            picPMM = True
    picHMM = False
    if min(indStartPredict+1, nbsamples)<nbsamples:
        if thMSE_forHMM[min(indStartPredict+1, nbsamples)-1]>thMSE_forHMM[min(indStartPredict+1, nbsamples)]:
            picHMM = True

    ###################################################
    # PLOTS
    
    # Lecture diff entre les MSE Num s'il existent
    numpy_dir     = os.path.join(data_dir,  'Numpy')
    filenameglob  = os.path.join(numpy_dir, 'NumInstantDiffMSE_FilterPredict_*'+f'_{indStartPredict}_*.npy')
    listefichiers = sorted(glob(filenameglob))

    # Plot Th MSE for PMM and HMM
    aPlot.PlotInstant_ThMSE('ThInstantMSE_PMM', 'PMM_PMM_tabMeanMSEInstantFilterPredict', 'PMM_PMM_tabStdMSEInstantFilterPredict', thMSE_forPMM, listefichiers, color=1)
    aPlot.PlotInstant_ThMSE('ThInstantMSE_HMM', 'PMM_HMM_tabMeanMSEInstantFilterPredict', 'PMM_HMM_tabStdMSEInstantFilterPredict', thMSE_forHMM, listefichiers, color=2)
    # Plot des Diff MSE Th et Num
    aPlot.PlotInstantDiff_ThMSE('ThInstantDiffMSE', 'diffNum_PMM_HMM_FilterPredict', diffTh_PMM_HMM, listefichiers)

    wPMM_MatCov, _ = np.linalg.eig(aParam_PMM.get_Gamma())
    wPMM_BBt, _    = np.linalg.eig(aParam_PMM.get_BBt())
    wHMM_MatCov, _ = np.linalg.eig(aParam_HMM.get_Gamma())
    wHMM_BBt, _    = np.linalg.eig(aParam_HMM.get_BBt())
    dictPickle_oneExp = {
        'surfThFilter'      : surfThFilter,
        'surfThPredict'     : surfThPredict,
        'indSeuil'          : indSeuil,

        'lastThFilterPMM'   : lastThFilterPMM,
        'lastThPredictPMM'  : lastThPredictPMM,
        'GammaPMM'          : aParam_PMM.get_Gamma(),
        'isMatCovHMM'       : aParam_PMM.is_MatCov_HMM(),
        'tupleParamPMM'     : aParam_PMM.get_abcde(),
        'A_PMM'             : aParam_PMM.get_A(),
        'BBt_PMM'           : aParam_PMM.get_BBt(),
        'eignormPMM_MatCov' : wPMM_MatCov/sum(wPMM_MatCov),
        'eignormPMM_BBt'    : wPMM_BBt/sum(wPMM_BBt),
        'picPMM'            : picPMM,
            
        'lastThFilterHMM'   : lastThFilterHMM,
        'lastThPredictHMM'  : lastThPredictHMM,
        'GammaHMM'          : aParam_HMM.get_Gamma(),
        'tupleParamHMM'     : aParam_HMM.get_abcde(),
        'A_HMM'             : aParam_HMM.get_A(),
        'BBt_HMM'           : aParam_HMM.get_BBt(),
        'eignormHMM_MatCov' : wHMM_MatCov/sum(wHMM_MatCov),
        'eignormHMM_BBt'    : wHMM_BBt/sum(wHMM_BBt),
        'picHMM'            : picHMM,
    }

    return dictPickle_oneExp
    # return (surfThFilter, surfThPredict, indSeuil, lastThFilterPMM, lastThPredict, aParam_PMM.get_abcde(), aParam_PMM.is_MatCov_HMM(), aParam_HMM.get_abcde())


if __name__ == '__main__':
    
    """
    python prg/ThMSEError_PMM.py --nbsamples 80 --indStartPredict 40 --plot
    python prg/ThMSEError_PMM.py --nbsamples 80 --indStartPredict 40 --gridsamples 11
    """

    #-------------------------- PARSER d'OPTIONS -----------------------#
    parser = argparse.ArgumentParser(description='Theoretical MSE for PMM - 1D, mean 0, var 1.')
    addParseToParser(parser, ['repobase', 'nbsamples', 'indStartPredict', 'gridsamples', 'seuilPredict', 'with2sigma'])
    args   = parser.parse_args()

    racine          = ''
    repobase        = args.repobase
    nbsamples       = args.nbsamples
    gridsamples     = args.gridsamples
    plot            = args.plot
    with2sigma      = args.with2sigma
    indStartPredict = args.indStartPredict
    seuilPredict    = args.seuilPredict
    verbose         = args.verbose
    if verbose>1: print('args=', args)
    if gridsamples!=0: plot = False

    if nbsamples<1:
        print("The number of samples should be at least 1! --> EXIT")
        exit(1)
    if nbsamples==1: # pas de dessin possible
        plot = False
    if indStartPredict<0:
        print("The index for starting prediction must be >= 0! --> EXIT")
        exit(1)

    data_dir = os.path.normpath(os.path.join(racine, repobase))

    # print('nbsamples       =', nbsamples)
    # print('indStartPredict =', indStartPredict)
    # print('verbose         =', verbose)

    #--------------------------- ALGORITHM ----------------------#

    if gridsamples == 0:
        
        # HMM avec un valeur propre à 0 dans BBt
        # b = 0.25
        # a = math.sqrt(1./(1-b*b))
        # print('a, b=', a, b)
        # ListeTupleToConsider = [(a, b, a*b*b, a*b, a*b)]
        # a, b = 0.9, -0.2
        # ListeTupleToConsider = [(a, b, a*b*b, a*b-0.2, a*b-0.4)]
        # ListeTupleToConsider = [(a, b, a*b*b, a*b, a*b-0.4)]
        # ListeTupleToConsider = [(0.6000000000000001, 0.2, 0.0, 0.8, 0.8)] #11.613509023181257, -1, (0.6000000000000001, 0.2, 0.0, 0.8, 0.8), False, (0.6000000000000001, 0.2, 0.024000000000000007, 0.12000000000000002, 0.12000000000000002)
        # ListeTupleToConsider = [(0.6000000000000001, 0.4, 0.0, 0.2, 0.2)] #0.02017793627272023, 0.0017366176515231477, 0, (0.6000000000000001, 0.4, 0.0, 0.2, 0.2), False, (0.6000000000000001, 0.4, 0.09600000000000003, 0.24000000000000005, 0.24000000000000005)
        # ListeTupleToConsider = [(0.8181818181818182, 0.36363636363636365, 0.2727272727272727, 0.7272727272727273, 0.7272727272727273)] #12.013671997831946, 28.561373179964043, -1, (0.8181818181818182, 0.36363636363636365, 0.2727272727272727, 0.7272727272727273, 0.7272727272727273), False, (0.8181818181818182, 0.36363636363636365, 0.1081893313298272, 0.2975206611570248, 0.2975206611570248)
        ListeTupleToConsider = [(0.6, 0.2, 0.1, 0.1, 0.9)] # modele avec MSE filter qui tend vers 0
        # ListeTupleToConsider = [(2/3, 0.0, 2/3, 1/3, 1/3)]
        # ListeTupleToConsider = [(0.5454545454545454, 0.18181818181818182, 0.0, 0.7272727272727273, 0.9090909090909092)] # modele avec MSE filter qui tend vers 0
        # ListeTupleToConsider = [(0.8, 0.2, 0.2, 0.6, 0.4)] 
        # ListeTupleToConsider = [(0.5454545454545454, 0.2727272727272727, 0.09090909090909091, 0.9090909090909092, 0.9090909090909092)] # Modele avec MSE predicting qui tend lentement vers 1
        # ListeTupleToConsider = [(0.5454545454545454, 0.36363636363636365, 0.5454545454545454, 0.8181818181818182, 0.8181818181818182)] # Modele avec MSE predicting qui ne tend pas vers 1
        # ListeTupleToConsider = [(0.6, 0.2, 0.8, 0.2, 0.4)] # Modele avec Pic dans PMM et dans HMM
        # ListeTupleToConsider = [(0.30000000000000004, 0.30000000000000004, 0.8, 0.0, 0.)]
    else:
        # sampling 
        start, stop = 0., 1.
        gridparam   = np.linspace(start, stop, num=gridsamples+1, dtype=float)[:-1] # on exclus ainsi 1
        print('gridparam=', gridparam)
        ListeTupleToConsider = list(product(gridparam, repeat=5))

    listParamPMM = []
    strparamValue = ''
    if len(ListeTupleToConsider)<100:
        for tupleparam in list(ListeTupleToConsider):
            # Vérification si le modele est acceptable théoriquement
            aParam_PMM, aParam_HMM = checkTh_PMM_HMM(*(tupleparam))
            if aParam_PMM != None:
                # Vérification si le modele est acceptable numériquement
                if checkNum_PMM_HMM(aParam_PMM, aParam_HMM) == True:
                    listParamPMM.append((aParam_PMM, aParam_HMM))
                print(aParam_PMM.get_abcde())
                print(aParam_PMM.get_Gamma())
                print(aParam_PMM.get_A())
                print(aParam_PMM.get_B())
                print(aParam_PMM.get_BBt())

        if len(ListeTupleToConsider) == 1:
            strparamValue = aParam_PMM.get_abcde_Str()
    else: # on parallélise
        with tqdm(total=len(ListeTupleToConsider)) as pbar:
            with concurrent.futures.ProcessPoolExecutor() as executor:
                # Vérification si le modele est acceptable théoriquement
                future_to_exp = {executor.submit(checkTh_PMM_HMM, *(tupleparam)): tupleparam for tupleparam in list(ListeTupleToConsider)}
                for future in concurrent.futures.as_completed(future_to_exp):
                    tupleparam = future_to_exp[future]
                    try:
                        aParam_PMM, aParam_HMM = future.result()
                        pbar.update(1)
                    except Exception as exc:
                        print('%r generated an exception: %s' % (tupleparam, exc))
                    else:
                        if aParam_PMM != None:
                            # Vérification si le modele est acceptable numériquement
                            if checkNum_PMM_HMM(aParam_PMM, aParam_HMM) == True:
                                listParamPMM.append((aParam_PMM, aParam_HMM))

    # print(listParamPMM)
    # input('attenet')

    # pour les plots
    data_dir = os.path.normpath(os.path.join(racine, repobase))
    plot_dir = rf.set_dir(data_dir, 'Plot')
    aPlot    = Plots(plot, plot_dir, strparamValue, indStartPredict, with2sigma=with2sigma)

    dictPickle = {}
    with tqdm(total=len(listParamPMM)) as pbar:
        with concurrent.futures.ProcessPoolExecutor() as executor:
            
            future_to_exp = {executor.submit(oneExperiment, tupleParam[0], tupleParam[1], nbsamples, indStartPredict, seuilPredict, data_dir, aPlot): (numExp, tupleParam) for numExp, tupleParam in enumerate(listParamPMM)}
            for future in concurrent.futures.as_completed(future_to_exp):
                numExp, tupleParam = future_to_exp[future]
                try:
                    dictPickle_oneExp = future.result()
                    pbar.update(1)
                except Exception as exc:
                    print('Tuple %r generated an exception: %s' % (tupleParam[0].get_abcde_Str_noround(), exc))
                else:
                    dictPickle[numExp] = dictPickle_oneExp
        
    # On sauvegarde le dico pickle
    lzma_dir = os.path.normpath(os.path.join(racine, 'lzma'))
    filename = os.path.join(lzma_dir, 'listResultsTh_'+str(gridsamples)+'.lzma')
    try:
        with lzma.open(filename, 'wb') as handle:
            pickle.dump(dictPickle, handle)
    except FileNotFoundError as exc:
        print(exc)
        exit(1)

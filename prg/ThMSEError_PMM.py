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
import math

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

        self.__paramPMM        = paramPMM
        self.__nbsamples       = nbsamples
        self.__indStartPredict = indStartPredict
        self.__minIndice       = min(self.__nbsamples, self.__indStartPredict+1)
        
        ######################################
        # Pour la partie filtrage
        self.__A       = paramPMM.get_A()
        # self.__BBt     = paramPMM.get_BBt()
        self.__b       = paramPMM.get_b()
        self.__alpha_1 = paramPMM.get_alpha_1()
        self.__alpha_2 = paramPMM.get_alpha_2()
        self.__alpha_3 = paramPMM.get_alpha_3()
        self.__alpha_4 = paramPMM.get_alpha_4()
        self.__beta_2  = paramPMM.get_beta_2()
        self.__beta_3  = paramPMM.get_beta_3()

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
        aPMM_Filter_1D     = PMM_Filter_1D(None, self.__paramPMM, self.__nbsamples)
        # generateur pour la variance sur la partie filtrage V[X_{n} | Y_0^{n}]
        generatorVarFilter = aPMM_Filter_1D.VARfilterg()

        tabGamma = np.zeros(shape=(self.__minIndice, self.__nbsamples))

        for colonne in range(0, self.__minIndice):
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
        
        # generateur puissance de A (prediction)
        if self.__indStartPredict+1 < self.__nbsamples:
            generatorPowA = self.__paramPMM.powerAg(self.__nbsamples-self.__indStartPredict-1)
            for colonne in range(self.__minIndice, self.__nbsamples):
                Ak    = next(generatorPowA)
                ligne = self.__indStartPredict
                tabGamma[ligne, colonne] = self.computeGammannpk(tabGamma[ligne, self.__indStartPredict], Ak)     # EQUATION 23
                for ligne in range(self.__indStartPredict-1, -1, -1):
                    tabGamma[ligne, colonne] = self.computeGammainpk(tabGamma[ligne, self.__indStartPredict], Ak) # EQUATION 24

        return tabGamma

    def computeInstantMSE(self, tabDiffGamma):
        diffTh_PMM_HMM = np.zeros(shape=(self.__nbsamples))

        ############ Partie Filtrage
        for colonne in range(0, self.__minIndice):
            sumcolonne = 0.
            for i in range(0, colonne+1):
                sumtemp = 0.
                for j in range(0, colonne+1):
                    if i == j:
                        Espij = 1.
                    else:
                        Apowij = np.linalg.matrix_power(self.__A, abs(i-j))
                        Espij  = self.__b*Apowij[1, 0] + Apowij[1, 1]
                    sumtemp += tabDiffGamma[j, colonne] * Espij
                sumcolonne += tabDiffGamma[i, colonne]*sumtemp

            diffTh_PMM_HMM[colonne] = sumcolonne

        ############ Partie Prédiction
        for colonne in range(self.__minIndice, self.__nbsamples):
                
            sumcolonne = 0.
            for i in range(0, self.__indStartPredict+1):
                sumtemp = 0.
                for j in range(0, self.__indStartPredict+1):
                    if i == j:
                        Espij = 1.
                    else:
                        Apowij = np.linalg.matrix_power(self.__A, abs(i-j))
                        Espij  = self.__b*Apowij[1, 0] + Apowij[1, 1]
                    sumtemp += tabDiffGamma[j, colonne] * Espij
                sumcolonne += tabDiffGamma[i, colonne]*sumtemp

            diffTh_PMM_HMM[colonne] = sumcolonne

        return diffTh_PMM_HMM

    def compute_ThMSE_ForPMM(self):

        # tableau recevant le résultat des calculs
        thMSE_forPMM      = np.zeros(shape=(self.__nbsamples))
        thMSE_forPMM_Snp1 = np.zeros(shape=(self.__nbsamples, 2, 2))

        ############ Partie Filtrage
        # Filtre et générateur de Variance
        aPMM_Filter_1D     = PMM_Filter_1D(None, self.__paramPMM, self.__nbsamples)
        generatorVarFilter = aPMM_Filter_1D.VARfilterg()
        for colonne in range(0, self.__minIndice):
            thMSE_forPMM[colonne], thMSE_forPMM_Snp1[colonne] = next(generatorVarFilter)
        
        ############ Partie Prédiction
        if self.__indStartPredict+1 < self.__nbsamples:
            _, Snp1 = next(generatorVarFilter)
            thMSE_forPMM[self.__indStartPredict+1]      = Snp1[0, 0]
            thMSE_forPMM_Snp1[self.__indStartPredict+1] = Snp1            
            # Prédicteur et générateur de Variance
            aPMM_Predict_1D     = PMM_Predict_1D(self.__paramPMM, self.__paramPMM, self.__paramPMM, self.__nbsamples, self.__indStartPredict)
            generatorVARPredict = aPMM_Predict_1D.VARpredictg(self.__nbsamples-(self.__indStartPredict+1)-1, Snp1)
            for colonne in range(self.__indStartPredict+2, self.__nbsamples):
                thMSE_forPMM[colonne], thMSE_forPMM_Snp1[colonne] = next(generatorVARPredict)

        return thMSE_forPMM, thMSE_forPMM_Snp1


def oneExperiment(aParam_PMM, aParam_HMM, nbsamples, indStartPredict, seuilPredict, data_dir, aPlot):

    minIndice = min(indStartPredict+1, nbsamples)

    ###################################################
    # Calcul coeff Gamma pour PMM et HMM
    ###################################################

    # Calcul des coefficients gamma pour un PMM
    aThMSE_PMM_Gamma = ThMSE_PMM_Gamma(aParam_PMM, nbsamples, indStartPredict)
    tabGamma_PMM     = aThMSE_PMM_Gamma.computeGamma()

    # Calcul des coefficients gamma pour un HMM
    aThMSE_HMM_Gamma = ThMSE_PMM_Gamma(aParam_HMM, nbsamples, indStartPredict)
    tabGamma_HMM     = aThMSE_HMM_Gamma.computeGamma()

    ###################################################
    # Calcul Diff MSE Th et comparaison avec les résultats Num s'ils existent
    ###################################################

    # Calcul de la diff entre les MSE th à partir de la diff des 2 tableaux gamma
    thMSE_forPMM, thMSE_forPMM_Snp1 = aThMSE_PMM_Gamma.compute_ThMSE_ForPMM()
    diffTh_PMM_HMM = aThMSE_PMM_Gamma.computeInstantMSE(tabGamma_PMM - tabGamma_HMM)
    # print('diffTh_PMM_HMM=', diffTh_PMM_HMM)
    # exit(1)
    thMSE_forHMM   = thMSE_forPMM + diffTh_PMM_HMM

    # Calcul des caractéristiques de prédiction
    surfThFilter  = np.sum(diffTh_PMM_HMM[0:minIndice])
    surfThPredict = np.sum(diffTh_PMM_HMM[minIndice-1:])
    # recherche de l'indice qui franchit le seuil
    indSeuil = -1
    for colonne in range(min(nbsamples, indStartPredict+1), nbsamples):
        if diffTh_PMM_HMM[colonne]<seuilPredict :
            indSeuil = colonne-min(nbsamples, indStartPredict+1)
            break
    
    lastThFilterPMM       = thMSE_forPMM[minIndice-1]
    lastThFilterPMM_Snp1  = thMSE_forPMM_Snp1[minIndice-1]
    lastThPredictPMM      = thMSE_forPMM[-1]
    lastThPredictPMM_Snp1 = thMSE_forPMM_Snp1[-1]
    lastThFilterHMM  = thMSE_forHMM[minIndice-1]
    lastThPredictHMM = thMSE_forHMM[-1]
    
    # print('lastThFilterPMM      =', lastThFilterPMM)
    # print('lastThPredictPMM     =', lastThPredictPMM)
    
    # print('lastThFilterPMM_Snp1 =', lastThFilterPMM_Snp1)
    # print('lastThPredictPMM_Snp1=', lastThPredictPMM_Snp1)

    # si le dernier filtré est plus grand que le premier prédit...
    picPMM = False
    if minIndice<nbsamples:
        if thMSE_forPMM[minIndice-1]>thMSE_forPMM[minIndice]:
            # print(thMSE_forPMM[minIndice-1])
            # print(thMSE_forPMM[minIndice])
            picPMM = True
    picHMM = False
    if minIndice<nbsamples:
        if thMSE_forHMM[minIndice-1]>thMSE_forHMM[minIndice]:
            picHMM = True

    ###################################################
    # PLOTS
    
    # Lecture diff entre les MSE Num s'il existent
    numpy_dir     = os.path.join(data_dir,  'Numpy')
    filenameglob  = os.path.join(numpy_dir, 'NumInstantDiffMSE_FilterPredict_*'+f'_{indStartPredict}_*.npy')
    listefichiers = sorted(glob(filenameglob))

    # Plot Th MSE for PMM and HMM
    aPlot.PlotInstant_ThMSE('ThInstantMSE_PMM', 'PMM_tabMeanMSEInstantFilterPredict', 'PMM_tabStdMSEInstantFilterPredict', thMSE_forPMM, listefichiers, color=1)
    aPlot.PlotInstant_ThMSE('ThInstantMSE_HMM', 'HMM_tabMeanMSEInstantFilterPredict', 'HMM_tabStdMSEInstantFilterPredict', thMSE_forHMM, listefichiers, color=2)
    # Plot des Diff MSE Th et Num
    aPlot.PlotInstantDiff_ThMSE('ThInstantDiffMSE', 'diffNum_PMM_HMM_FilterPredict', diffTh_PMM_HMM, listefichiers)

    PMM_ValP_MatCov, PMM_VectP_MatCov = np.linalg.eig(aParam_PMM.get_Gamma())
    PMM_ValP_BBt,    PMM_VectP_BBt    = np.linalg.eig(aParam_PMM.get_BBt())
    HMM_ValP_MatCov, HMM_VectP_MatCov = np.linalg.eig(aParam_HMM.get_Gamma())
    HMM_ValP_BBt,    HMM_VectP_BBt    = np.linalg.eig(aParam_HMM.get_BBt())

    # print('det Gamma=', np.linalg.det(aParam_PMM.get_Gamma()))
    # print('det BBt * det Q1=', np.linalg.det(aParam_PMM.get_BBt()) * np.linalg.det(aParam_PMM.get_Q1()))
    print('lastThPredictPMM=', lastThPredictPMM)

    dictPickle_oneExp = {
        'surfThFilter'      : surfThFilter,
        'surfThPredict'     : surfThPredict,
        'indSeuil'          : indSeuil,

        'lastThFilterPMM'   : lastThFilterPMM,
        'lastThPredictPMM'  : lastThPredictPMM,
        'GammaPMM'          : aParam_PMM.get_Gamma(),
        'det_GammaPMM'      : np.linalg.det(aParam_PMM.get_Gamma()),
        'isMatCovHMM'       : aParam_PMM.is_MatCov_HMM(),
        'tupleParamPMM'     : aParam_PMM.get_abcde(),
        'A_PMM'             : aParam_PMM.get_A(),
        'BBt_PMM'           : aParam_PMM.get_BBt(),
        'det_BBt_PMM'       : np.linalg.det(aParam_PMM.get_BBt()),
        'PMM_ValP_MatCov'   : PMM_ValP_MatCov,
        'PMM_VectP_MatCov'  : PMM_VectP_MatCov,
        'PMM_ValP_BBt'      : PMM_ValP_BBt,
        'PMM_VectP_BBt'     : PMM_VectP_BBt,
        'picPMM'            : picPMM,

        'lastThFilterHMM'   : lastThFilterHMM,
        'lastThPredictHMM'  : lastThPredictHMM,
        'GammaHMM'          : aParam_HMM.get_Gamma(),
        'det_GammaHMM'      : np.linalg.det(aParam_HMM.get_Gamma()),
        'tupleParamHMM'     : aParam_HMM.get_abcde(),
        'A_HMM'             : aParam_HMM.get_A(),
        'BBt_HMM'           : aParam_HMM.get_BBt(),
        'det_BBt_HMM'       : np.linalg.det(aParam_HMM.get_BBt()),
        'HMM_ValP_MatCov'   : HMM_ValP_MatCov,
        'HMM_VectP_MatCov'  : HMM_VectP_MatCov,
        'HMM_ValP_BBt'      : HMM_ValP_BBt,
        'HMM_VectP_BBt'     : HMM_VectP_BBt,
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

        # ListeTupleToConsider = [(a, b, a*b*b, a*b, a*b)]
        # a, b = 0.9, -0.2
        # ListeTupleToConsider = [(a, b, a*b*b, a*b-0.2, a*b-0.4)]
        # ListeTupleToConsider = [(0.7000000000000001, 0.9, 0.7000000000000001, 0.6000000000000001, 0.9)]
        # ListeTupleToConsider = [(0.8, 0.5, 0.9, 0.7000000000000001, 0.1)]
        # ListeTupleToConsider = [(0.9, 0.8, 0.9, 0.9, 0.9)]
        # ListeTupleToConsider = [(0.9, 0.5, 0.0, 0.8, 0.8)]
        # ListeTupleToConsider = [(0.9, 0.8, 0.9, 0.9, 0.9)]
        # ListeTupleToConsider = [(0.5, 0.0, 0.5, 0.5, 0.5)]
        # ListeTupleToConsider = [(0.6000000000000001, 0.9, 0.9, 0.7000000000000001, 0.7000000000000001)]
        # ListeTupleToConsider = [(0.1, 0.8, 0.9, 0.5, 0.5)]
        # ListeTupleToConsider = [(0.8181818181818182, 0.36363636363636365, 0.2727272727272727, 0.7272727272727273, 0.7272727272727273)]
 
        # Tous les modeles d'une grille 10 dont la MSE de filtrage converge vers 0. 
        # PREDICTION indique que la MSE de prediction ne tend pas vers 1
        ListeTupleToConsider = [(0.1, 0.9, 0.6000000000000001, 0.30000000000000004, 0.30000000000000004)] # PREDICTION
        # ListeTupleToConsider = [(0.5, 0.0, 0.5, 0.5, 0.5)]                                                # PREDICTION
        # ListeTupleToConsider = [(0.1, 0.8, 0.9, 0.5, 0.5)]                                                # PREDICTION
        # ListeTupleToConsider = [(0.9, 0.4, 0.9, 0.30000000000000004, 0.30000000000000004)]                # PREDICTION
        # ListeTupleToConsider = [(0.8, 0.5, 0.9, 0.7000000000000001, 0.1)]
        # ListeTupleToConsider = [(0.2, 0.5, 0.2, 0.9, 0.1)]
        # ListeTupleToConsider = [(0.30000000000000004, 0.5, 0.30000000000000004, 0.8, 0.8)]                # PREDICTION
        # ListeTupleToConsider = [(0.6000000000000001, 0.8, 0.9, 0.6000000000000001, 0.6000000000000001)]   # PREDICTION
        # ListeTupleToConsider = [(0.9, 0.8, 0.9, 0.9, 0.9)]                                                # PREDICTION
        # ListeTupleToConsider = [(0.30000000000000004, 0.9, 0.30000000000000004, 0.4, 0.4)]
        # ListeTupleToConsider = [(0.6000000000000001, 0.9, 0.9, 0.7000000000000001, 0.7000000000000001)]   # PREDICTION
        # ListeTupleToConsider = [(0.7000000000000001, 0.9, 0.7000000000000001, 0.6000000000000001, 0.9)]
        
        # 1 cas particullier
        # ListeTupleToConsider = [(0.8, 0.5, 0.9, 0.7000000000000001, 0.1)] # modele 5 de la table 2
    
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
            aParam_PMM, aParam_HMM = checkTh_PMM_HMM(*tupleparam)
            if aParam_PMM != None:
                
                # Vérification si le modele est acceptable numériquement
                if checkNum_PMM_HMM(aParam_PMM, aParam_HMM) == True:
                    listParamPMM.append((aParam_PMM, aParam_HMM))
                # print(aParam_PMM.get_abcde())
                # print(aParam_PMM.get_Gamma())
                # print(aParam_PMM.get_A())
                # print(aParam_PMM.get_B())
                # print(aParam_PMM.get_BBt())
                
                # beta_1  = aParam_PMM.get_beta_1()
                # beta_2  = aParam_PMM.get_beta_2()
                # beta_3  = aParam_PMM.get_beta_3()
                # alpha_1 = aParam_PMM.get_alpha_1()
                # alpha_2 = aParam_PMM.get_alpha_2()
                # alpha_3 = aParam_PMM.get_alpha_3()
                # alpha_4 = aParam_PMM.get_alpha_4()
                # O     = beta_1
                # P     = 2*alpha_2*beta_2
                # Q     = alpha_2**2*beta_3
                # delta = P*P-4*O*Q
                # print('delta=', delta)
                # print('alpha_1=', alpha_1)
                # print('alpha1_1=', -alpha_2*beta_2/beta_1)
                # print('alpha1_1=', -P/(2*O))
                
                # print('aParam_PMM = ', aParam_PMM.get_abcde_Str_noround())
                # print('aParam_HMM = ', aParam_HMM.get_abcde_Str_noround())
                
                # print('aParam_PMM.get_A()=', aParam_PMM.get_A())
                # print('aParam_PMM.get_B()=', aParam_PMM.get_B())
                # print('aParam_PMM.get_BBt()=', aParam_PMM.get_BBt())
                # B1 = 1./(math.sqrt(beta_1+beta_3)) * aParam_PMM.get_BBt()
                # print('B1=', B1)
                # print('B1*B1t=', np.dot(B1, np.transpose(B1)))
                # B2 = 1./(math.sqrt(beta_1+beta_3)) * np.array([[-beta_1, beta_2],[-beta_2, beta_3]])
                # print('B2=', B2)
                # print('B2*B2t=', np.dot(B2, np.transpose(B2)))
                
                # O     = alpha_3**2
                # P     = beta_3*(1.-alpha_1**2)-beta_1*alpha_3**2+2.*beta_2*alpha_1*alpha_3
                # Q     = beta_2**2-beta_1*beta_3
                # delta = P*P-4*O*Q
                # print('delta=', delta)

        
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

    # pour les plots
    data_dir = os.path.normpath(os.path.join(racine, repobase))
    plot_dir = rf.set_dir(data_dir, 'Plot')
    aPlot    = Plots(plot, plot_dir, strparamValue, indStartPredict, with2sigma=with2sigma)

    dictPickle = {}
    if len(listParamPMM) > 100:  # dans le cas ou on traite une grille cela valut le coup de paralléliser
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
    else:
        for numExp, tupleParam in enumerate(listParamPMM):
            dictPickle[numExp] = oneExperiment(tupleParam[0], tupleParam[1], nbsamples, indStartPredict, seuilPredict, data_dir, aPlot)
    
    # On sauvegarde le dico pickle
    lzma_dir = os.path.normpath(os.path.join(racine, 'lzma'))
    filename = os.path.join(lzma_dir, f'listResultsTh_{gridsamples}_{nbsamples}_{indStartPredict}.lzma')
    try:
        with lzma.open(filename, 'wb') as handle:
            pickle.dump(dictPickle, handle)
    except FileNotFoundError as exc:
        print(exc)
        exit(1)

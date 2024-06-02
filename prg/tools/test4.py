import sys, os
import math
import numpy as np
import scipy as sc
import path
import pprint as pp

# directory reach
directory = path.Path(__file__)
# setting path
sys.path.append(directory.parent.parent)

from Param_PMM import Param_PMM, checkTh_PMM_HMM
from settings.plot_settings import *

# pour vérifier la nullité des déterminants
from settings.parser    import EPS

#########################################################################
# Calcul pour la section 5 (limites de filtrage et de lissage) 
#      du rapport personnel qui accompagne ce projet
#########################################################################

def getSolFiltrage(aParam):
    beta_1  = aParam.get_beta_1()
    beta_2  = aParam.get_beta_2()
    beta_3  = aParam.get_beta_3()
    alpha_1 = aParam.get_alpha_1()
    # alpha_2 = aParam.get_alpha_2()
    alpha_3 = aParam.get_alpha_3()
    # alpha_4 = aParam.get_alpha_4()
    # print('beta_1=', beta_1)
    # print('beta_2=', beta_2)
    # print('beta_3=', beta_3)
    # print('alpha_1=', alpha_1)
    # print('alpha_3=', alpha_3)

    O = alpha_3*alpha_3
    P = beta_3*(1-alpha_1*alpha_1)-beta_1*alpha_3*alpha_3+2*beta_2*alpha_1*alpha_3
    Q = beta_2*beta_2-beta_1*beta_3
    Discrimnant = P*P-4*O*Q
    if O != 0.:
        Sol1 = (-P+math.sqrt(Discrimnant))/(2*O)
        Sol2 = (-P-math.sqrt(Discrimnant))/(2*O)
    else:
        Sol1 = -Q/P
        Sol2 = Sol1
    
    if Sol1>=0 and Sol1<=1: 
        return Sol1
    else:
        return Sol2

def getSolLissage(aParam):
    
    beta_1  = aParam.get_beta_1()
    beta_2  = aParam.get_beta_2()
    beta_3  = aParam.get_beta_3()
    alpha_1 = aParam.get_alpha_1()
    alpha_2 = aParam.get_alpha_2()
    alpha_3 = aParam.get_alpha_3()
    alpha_4 = aParam.get_alpha_4()
    # print('beta_1=', beta_1)
    # print('beta_2=', beta_2)
    # print('beta_3=', beta_3)
    # print('alpha_1=', alpha_1)
    # print('alpha_3=', alpha_3)
    LambdaMatrix = np.array([
        [1-alpha_1*alpha_1,  -2*alpha_1*alpha_2,                -alpha_2*alpha_2],
        [ -alpha_1*alpha_3, 1-alpha_1*alpha_4-alpha_2*alpha_3,  -alpha_2*alpha_4],
        [ -alpha_3*alpha_3,  -2*alpha_3*alpha_4,               1-alpha_4*alpha_4]])
    # print('LambdaMatrix=', LambdaMatrix)
    
    BetaVector = np.array([beta_1, beta_2, beta_3])
    # print('BetaVector=', BetaVector)
    
    detLambdaMatrix = np.linalg.det(LambdaMatrix)
    if detLambdaMatrix>EPS: # determinant != 0
        print('  DET == OK')
        # Solution du système par inversion de la matrice
        Sol = np.dot(np.linalg.inv(LambdaMatrix), BetaVector)
        print('Sol = ', Sol)
        # Sol = sc.linalg.lstsq(LambdaMatrix, BetaVector)[0] # kif-kif
        # print('***Sol=', Sol)
        limXX = Sol[0]
        limXY = Sol[1]
        limYY = Sol[2]
        return (limXX, limXY, limYY)
    else:
        print('  DET != OK')
        
        # Règle de Kramer : https://fr.wikipedia.org/wiki/Règle_de_Cramer
        #################################################################
        # det matrice A
        print('  detLambdaMatrix=', detLambdaMatrix)
        # det matrice A_0
        LambdaMatrix_0       = LambdaMatrix.copy()
        LambdaMatrix_0[:, 0] = BetaVector.T
        detLambdaMatrix_0    = np.linalg.det(LambdaMatrix_0)
        print('  detLambdaMatrix_0=', detLambdaMatrix_0)
        # det matrice A_1
        LambdaMatrix_1       = LambdaMatrix.copy()
        LambdaMatrix_1[:, 1] = BetaVector.T
        detLambdaMatrix_1    = np.linalg.det(LambdaMatrix_1)
        print('  detLambdaMatrix_1=', detLambdaMatrix_1)
        # det matrice A_2
        LambdaMatrix_2       = LambdaMatrix.copy()
        LambdaMatrix_2[:, 2] = BetaVector.T
        detLambdaMatrix_2    = np.linalg.det(LambdaMatrix_2)
        print('  detLambdaMatrix_2=', detLambdaMatrix_2)
        
        # 2 possibilités :
        #   #1- Si l'un de 3 déterminants de A_0, A_1 ou A_2 n'est pas égal à 0
        #   #2- Si les 3 déterminants sont tous nuls : soit pas de solution, soit une infinité de solutions
        # Possibilité #1
        if detLambdaMatrix_0>EPS or detLambdaMatrix_0>EPS or detLambdaMatrix_0>EPS:
            return (None, None, None) # pas de solution
        else: # Possibilité #2
            print('LambdaMatrix=')
            pp.pprint(LambdaMatrix)
            print('rang=', np.linalg.matrix_rank(LambdaMatrix))
            Sol = sc.linalg.lstsq(LambdaMatrix, BetaVector)[0]
            print('***Sol=', Sol)
            limXX = Sol[0]
            limXY = Sol[1]
            limYY = Sol[2]
            return (limXX, limXY, limYY)
        
    # Impossible d'arriver ici !
    return (None, None, None)


if __name__ == '__main__':
    
    tupleParamPMM = (0.6, 0.2, 0.1, 0.1, 0.9)
    # Filtrage:
    # - HMM : tend vers 0.94 FAUX (tend vers 0.7)
    # - PMM : tend vers 0    VRAI
    # Prediction:
    # - HMM : tend vers 1.0  VRAI
    # - PMM : tend vers 1.0  VRAI
    
    # tupleParamPMM = (2/3, 0.0, 2/3, 1/3, 1/3)
    # Filtrage:
    # - HMM : tend vers 1.  VRAI (constant à 1)
    # - PMM : tend vers 0.  VRAI
    # Prediction:
    # - HMM : tend vers 1.  VRAI (constant à 1)
    # - PMM : tend vers 1/3 FAUX (tend vers 0.5)
    
    tupleParamPMM = (0.5454545454545454, 0.2727272727272727, 0.09090909090909091, 0.9090909090909092, 0.9090909090909092)
    # tupleParamPMM = (0.5454545454545454, 0.2727272727272727, 0.04057099924868519, 0.14876033057851237, 0.14876033057851237) # C'est le HMM du précédent!
    
    
    aParam_PMM, aParam_HMM = checkTh_PMM_HMM(*tupleParamPMM)
    if aParam_PMM == None: 
        print('Modele non conforme')
        exit(1)

    # Limite pour le filtrage
    ##############################################################
    Sol_FiltrageHMM = getSolFiltrage(aParam_HMM)
    if Sol_FiltrageHMM is not None:
        print('Sol_FiltrageHMM=', Sol_FiltrageHMM)
        
    Sol_FiltragePMM = getSolFiltrage(aParam_PMM)
    if Sol_FiltragePMM is not None:
        print('Sol_FiltragePMM=', Sol_FiltragePMM)

    # Limite pour le Lissage
    ##############################################################
    Sol_LissageHMM = getSolLissage(aParam_HMM)
    if Sol_LissageHMM is not None:
        print('Sol_LissageHMM=', Sol_LissageHMM[0])
        
    Sol_LissagePMM = getSolLissage(aParam_PMM)
    if Sol_LissagePMM is not None:
        print('Sol_LissagePMM=', Sol_LissagePMM[0])
    

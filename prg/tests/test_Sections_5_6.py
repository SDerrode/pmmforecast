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

from tools.Param_PMM import Param_PMM, checkTh_PMM_HMM
from settings.plot_settings import *

# pour vérifier la nullité des déterminants
from settings.parser import EPS

#########################################################################
# Calcul pour les sections 5 et 6 (limites de filtrage et de lissage) 
#      du rapport personnel qui accompagne ce projet
#########################################################################

def getSolFiltrage(aParam):
    beta_1  = aParam.get_beta_1()
    beta_2  = aParam.get_beta_2()
    beta_3  = aParam.get_beta_3()
    alpha_1 = aParam.get_alpha_1()
    alpha_3 = aParam.get_alpha_3()

    O = alpha_3*alpha_3
    P = beta_3*(1-alpha_1*alpha_1)-beta_1*alpha_3*alpha_3+2*beta_2*alpha_1*alpha_3
    Q = beta_2*beta_2-beta_1*beta_3
    
    print('  O=', O)
    print('  Q=', Q)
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
    # print('A  =', aParam.get_A())
    # print('B  =', aParam.get_B())
    # print('BBt=', aParam.get_BBt())

    LambdaMatrix = np.array([
        [1-alpha_1*alpha_1,  -2*alpha_1*alpha_2,                -alpha_2*alpha_2],
        [ -alpha_1*alpha_3, 1-alpha_1*alpha_4-alpha_2*alpha_3,  -alpha_2*alpha_4],
        [ -alpha_3*alpha_3,  -2*alpha_3*alpha_4,               1-alpha_4*alpha_4]])
    # print('LambdaMatrix=', LambdaMatrix)
    
    BetaVector = np.array([beta_1, beta_2, beta_3])
    # print('BetaVector=', BetaVector)
    
    detLambdaMatrix = np.linalg.det(LambdaMatrix)
    print('det = ', detLambdaMatrix)
    print('det = ', beta_1*beta_3-beta_2**2)
    
    if detLambdaMatrix>10*EPS:
        print('  DET != 0')
        # Solution du système par inversion de la matrice
        Sol = np.dot(np.linalg.inv(LambdaMatrix), BetaVector)
        print('Sol = ', Sol)
        # Sol = sc.linalg.lstsq(LambdaMatrix, BetaVector)[0] # kif-kif
        # print('***Sol=', Sol)
        # limXX = Sol[0]
        # limXY = Sol[1]
        # limYY = Sol[2]
        return (Sol[0], Sol[1], Sol[2])
    else:
        print('  DET == 0  <-----------')
        
        # Règle de Cramer : https://fr.wikipedia.org/wiki/Règle_de_Cramer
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
            print('***Sol=', sc.linalg.lstsq(LambdaMatrix, BetaVector.T))
            print('***Sol[0]=', Sol)
            # limXX = Sol[0]
            # limXY = Sol[1]
            # limYY = Sol[2]
            
            # s=0
            # T = 2*beta_2+2*beta_3 + s
            # V = 3*beta_2+  beta_3 + s
            # print('V, T =', V, T) 
            return (Sol[0], Sol[1], Sol[2])
        
    # Impossible d'arriver ici !
    return (None, None, None)


if __name__ == '__main__':
    
    # tupleParamPMM = (0.6, 0.2, 0.1, 0.1, 0.9)
    # tupleParamPMM = (0.5454545454545454, 0.2727272727272727, 0.09090909090909091, 0.9090909090909092, 0.9090909090909092)
    # tupleParamPMM = (0.5454545454545454, 0.2727272727272727, 0.04057099924868519, 0.14876033057851237, 0.14876033057851237) # C'est le HMM du précédent!
    # tupleParamPMM = (0.6, 0.2, 0.8, 0.2, 0.4)
    
    # tupleParamPMM = (0.5, -0.2, 0.020000000000000004, -0.004000000000000001, -0.5) # modele avec d=bc
    
    # a, b = tupleParamPMM[0], tupleParamPMM[1]
    # tupleParamPMM = (a, b, a*b*b, a*b, a*b)
    
    # a, b, c, d, e = 0.8181818181818182, 0.36363636363636365, 0.2727272727272727, 0.7272727272727273, 0.7272727272727273
    # tupleParamPMM = (a, b, c, b*c, e) # modele avec d=bc
    
    # tupleParamPMM = (0.1, 0.8, 0.9, 0.5, 0.5) # MSE pred tend vers 0.62
    
    # a, b = 0.9, -0.2
    # tupleParamPMM = (a, b, a*b*b, a*b-0.2, a*b-0.4)
    
    tupleParamPMM = (0.1, 0.9, 0.6000000000000001, 0.30000000000000004, 0.30000000000000004) # PREDICTION
    # tupleParamPMM = (0.5, 0.0, 0.5, 0.5, 0.5)                                                # PREDICTION
    # tupleParamPMM = (0.1, 0.8, 0.9, 0.5, 0.5)                                                # PREDICTION
    # tupleParamPMM = (0.9, 0.4, 0.9, 0.30000000000000004, 0.30000000000000004)                # PREDICTION
    # tupleParamPMM = (0.8, 0.5, 0.9, 0.7000000000000001, 0.1)
    # tupleParamPMM = (0.2, 0.5, 0.2, 0.9, 0.1)
    # tupleParamPMM = (0.30000000000000004, 0.5, 0.30000000000000004, 0.8, 0.8)                # PREDICTION
    # tupleParamPMM = (0.6000000000000001, 0.8, 0.9, 0.6000000000000001, 0.6000000000000001)   # PREDICTION
    # tupleParamPMM = (0.9, 0.8, 0.9, 0.9, 0.9)                                                # PREDICTION
    # tupleParamPMM = (0.30000000000000004, 0.9, 0.30000000000000004, 0.4, 0.4)                # PREDICTION
    # tupleParamPMM = (0.6000000000000001, 0.9, 0.9, 0.7000000000000001, 0.7000000000000001)   # PREDICTION
    # tupleParamPMM = (0.7000000000000001, 0.9, 0.7000000000000001, 0.6000000000000001, 0.9)
    
    
    aParam_PMM, aParam_HMM = checkTh_PMM_HMM(*tupleParamPMM)
    if aParam_PMM == None: 
        print('Modele non conforme')
        exit(1)

    # Limite pour le filtrage
    ##############################################################
    # Limite_FiltrageHMM = getSolFiltrage(aParam_HMM)
    # if Limite_FiltrageHMM is not None:
    #     print('Limite_FiltrageHMM=', Limite_FiltrageHMM)
        
    # Limite_FiltragePMM = getSolFiltrage(aParam_PMM)
    # if Limite_FiltragePMM is not None:
    #     print('Limite_FiltragePMM=', Limite_FiltragePMM)

    # Limite pour le Lissage
    ##############################################################
    # Limite_LissageHMM = getSolLissage(aParam_HMM)
    # if Limite_LissageHMM is not None:
    #     print('Limite_LissageHMM=', Limite_LissageHMM[0])
        
    Limite_LissagePMM = getSolLissage(aParam_PMM)
    if Limite_LissagePMM is not None:
        print('Limite_LissagePMM=', Limite_LissagePMM[0])
        
    
    # A   = aParam_PMM.get_A()
    # BBt = aParam_PMM.get_BBt()
    # print('A  =', aParam_PMM.get_A())
    # print('B  =', aParam_PMM.get_B())
    # print('BBt=', aParam_PMM.get_BBt())
    # print('det BBt=', np.linalg.det(aParam_PMM.get_BBt()))
    
    # matrice= np.zeros(shape=(2,2))
    
    # matrice[0,0] = 0.10099889 
    # matrice[0,1] = -0.09900111
    # matrice[1,0] = -0.09900111
    # matrice[1,1] = 0.10099889
    
    # print('matrice=', matrice)
    # for i in range(4):
    #     matrice = np.dot(A, np.dot(matrice, A.T))+BBt
    #     print('matrice=', matrice)
        
        

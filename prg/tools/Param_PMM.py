#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import path
import pickle

# directory reach and # setting path
directory = path.Path(__file__)
sys.path.append(directory.parent.parent)

import typing

import numpy as np
import scipy as sc
from scipy import linalg as LA

import warnings
warnings.filterwarnings('error')

import pprint
pp = pprint.PrettyPrinter(width=100)

from settings.parser    import EPS

def check_CovMatrix(matrix) -> bool:
    w, v = LA.eig(matrix)
    # print('w=', w/sum(w))
    # print('v=', v)
    if np.all(np.logical_not(np.iscomplex(w))) == False or np.all(w>0.) == False:
        return False
    return True

def checkTh_PMM_HMM(a, b, c, d, e):
    aParam_PMM = Param_PMM(a, b, c, d, e)
    aParam_HMM = Param_PMM(a, b, a*b*b, a*b, a*b)
    if aParam_PMM.isModeleOK() and aParam_HMM.isModeleOK():
        return aParam_PMM, aParam_HMM
    return None, None

# classe gérant la matrice de covariance d'un PMM
# cas particulier de moyennes nulles, de variances unités et de signaux 1D
class Param_PMM:

    def __init__(self, a: float, b: float, c: float, d: float, e: float) -> None:

        self.__a = a
        self.__b = b
        self.__c = c
        self.__d = d
        self.__e = e

        self.__ModeleOK = True

        # impossible a cause  des calculs $Q_2^{-1}$ (on doit diviser par $1-b^2$)
        if self.__b == 1. or self.__b == -1.:
             self.__ModeleOK = False
             return
        # impossible pour le calcul MSE car cela entraine $alpha_3=beta_3=0$ 
        if self.__c == 1. or self.__c == -1.:
             self.__ModeleOK = False
             return 

        # modele PMM
        self.__set_Gamma()
        if self.__ModeleOK == False: return
        self.__set_initial_law()
        self.__set_noiseUV()
        self.__set_A_BBt()

    def get_b(self) -> float:
        return self.__b
    def get_Gamma(self) -> np.ndarray:
        return self.__Gamma
    def get_A(self) -> np.ndarray:
        return self.__A
    def get_A13col(self) -> np.ndarray:
        return self.__A[:, 0][:, np.newaxis]
    def get_A13lig(self) -> np.ndarray:
        return self.__A[:, 0]
    def get_A24col(self) -> np.ndarray:
        return self.__A[:, 1][:, np.newaxis]
    def get_A24lig(self) -> np.ndarray:
        return self.__A[:, 1]
    def get_B(self) -> np.ndarray:
        return self.__B
    def get_BBt(self) -> np.ndarray:
        return self.__BBt
    def get_Q1(self) -> np.ndarray:
        return self.__Q1
    def get_Q2(self) -> np.ndarray:
        return self.__Q2
    def get_Mu0(self) -> np.ndarray:
        return self.__Mu0
    def get_Gamma0(self) -> np.ndarray:
        return self.__Gamma0
    def get_MuNoise(self) -> np.ndarray:
        return self.__MuNoise
    def get_GammaNoise(self) -> np.ndarray:
        return self.__GammaNoise
    def get_alpha_1(self):
        return self.__A[0, 0]
    def get_alpha_2(self):
        return self.__A[0, 1]
    def get_alpha_3(self):
        return self.__A[1, 0]
    def get_alpha_4(self):
        return self.__A[1, 1]
    def get_alpha_1234(self):
        return self.get_alpha_1(), self.get_alpha_2(), self.get_alpha_3(), self.get_alpha_4()
    def get_beta_1(self):
        return self.__BBt[0, 0]
    def get_beta_2(self):
        return self.__BBt[0, 1]
    def get_beta_3(self):
        return self.__BBt[1, 1]
    def get_beta_123(self):
        return self.get_beta_1(), self.get_beta_2(), self.get_beta_3()
    

    def isModeleOK(self):
        return self.__ModeleOK
    def is_MatCov_HMM(self) -> bool:
        return self.__check_if_HMM()
    
    def get_abcde_Str(self) -> str :
        return f'a={round(self.__a,2)}, b={round(self.__b,2)}, c={round(self.__c,2)}, d={round(self.__d,2)}, e={round(self.__e, 2)}'
    def get_abcde_Str_noround(self) -> str :
        return f'a={self.__a}, b={self.__b}, c={self.__c}, d={self.__d}, e={self.__e}'
    def get_abcde(self) -> tuple[float, float, float, float, float] :
        return self.__a, self.__b, self.__c, self.__d, self.__e
    
    def __set_Gamma(self):
        self.__Gamma = np.array([[1., self.__b, self.__a, self.__d], [self.__b, 1., self.__e, self.__c], [self.__a, self.__e, 1., self.__b], [self.__d, self.__c, self.__b, 1.]])
        self.__ModeleOK = check_CovMatrix(self.__Gamma)
        self.__Q1 = self.__Gamma[0:2, 0:2]
        self.__Q2 = self.__Gamma[2:4, 0:2]
    def __set_initial_law(self) -> None:
        self.__Mu0    = np.array([0., 0.])
        self.__Gamma0 = np.array([[1., self.__b], [self.__b, 1.]])
    def __set_noiseUV(self) -> None:
        self.__MuNoise    = np.array([0., 0.])
        self.__GammaNoise = np.array([[1., 0.], [0., 1.]])

    def __set_A_BBt(self) -> None:
        if not self.__ModeleOK: return
        
        # Q1 = np.array([[self.__a, self.__e], [self.__d, self.__c]])
        # Q2 = np.array([[1., self.__b],       [self.__b, 1.]])

        # A matrix
        try:
            self.__A = self.__Q2.dot(sc.linalg.inv(self.__Q1, check_finite=True))
        except LA.LinAlgError :
            self.__ModeleOK = False
            return
        except Warning:
            self.__ModeleOK = False
            return
        # vérification == OK
        # Abis = np.zeros(shape=(2,2))
        # Abis[0,0] = self.__a-self.__b*self.__e
        # Abis[0,1] = self.__e-self.__b*self.__a
        # Abis[1,0] = self.__d-self.__b*self.__c
        # Abis[1,1] = self.__c-self.__b*self.__d
        # Abis /= (1-self.__b*self.__b)
        # print('self.__A=', self.__A)
        # print('Abis=', Abis)
        # exit(1)
        
        # BBt matrix
        self.__BBt = self.__Q1 - self.__A.dot(np.transpose(self.__Q2))
        self.__ModeleOK = check_CovMatrix(self.__BBt)
        # vérification == OK
        # BBtbis = np.zeros(shape=(2,2))
        # BBtbis[0,0] = 1-(self.__a*self.__a+self.__e*self.__e-2*self.__a*self.__b*self.__e)/(1-self.__b*self.__b)
        # BBtbis[0,1] = self.__b-(self.__a*self.__d+self.__c*self.__e-self.__b*self.__d*self.__e-self.__a*self.__b*self.__c)/(1-self.__b*self.__b)
        # BBtbis[1,0] = BBtbis[0,1]
        # BBtbis[1,1] = 1-(self.__c*self.__c+self.__d*self.__d-2*self.__b*self.__c*self.__d)/(1-self.__b*self.__b)
        # print('self.__BBt=', self.__BBt)
        # print('BBtbis=', BBtbis)
        # exit(1)
        
        # B matrix
        try:
            self.__B, err = sc.linalg.sqrtm(self.__BBt, disp=False)
            if err > EPS:
                self.__ModeleOK = False
                return
        except Warning:
            self.__ModeleOK = False
            return
    
     # generateur calculant la puissance kieme de la matrice A
    def powerAg(self, nb : int) -> np.ndarray:
        A = self.__A.copy()
        yield A
        for i in range(1, nb):
            A = A.dot(self.__A)
            yield A

    def __check_if_HMM(self) -> bool:
        return  self.__c == self.__a*self.__b*self.__b and self.__d == self.__a*self.__b and self.__e == self.__a*self.__b

    def __repr__(self) -> str:
        S ='MatCov = ' + pp.pformat(self.__Gamma) + '\nA = ' + pp.pformat(self.__A) + '\nBBT = ' + pp.pformat(self.__BBt)
        return S


# classe gérant un générateur de models PMM (sous forme de liste de leur 5 parametres : a, b, c, d, e)
class Generator_Param_PMM:

    def __init__(self, filename=None, param=(None, None, None, None, None), paramsetnumber=None):
        self.filename       = filename
        self.param          = param
        self.paramsetnumber = paramsetnumber

    def get_nbProcessedModels(self) -> int: 
        if self.param != (None, None, None, None, None):
            return 1
        elif self.paramsetnumber != None:
            return 1
        elif self.filename != None:
            with open(self.filename, 'rb') as f:
                dicoPickle = pickle.load(f)
            return len(dicoPickle['ListeTupleOK'])
        else:
            return 0

    def __paramset(self):
        a, b, c, d, e = 0., 0., 0., 0., 0.
        if self.paramsetnumber==0:
            a, b    = 0.9, -0.2
            c, d, e = a*b*b, a*b, a*b-0.4
        elif self.paramsetnumber==1:
            a, b    = 0.9, -0.2
            c, d, e = a*b*b, a*b-0.2, a*b-0.4
        return a, b, c, d, e
    
    def getnextparams(self):

        if self.param != (None, None, None, None, None):
            yield Param_PMM(*(self.param))
        elif self.paramsetnumber != None:
            yield Param_PMM(*(self.__paramset()))
        elif self.filename != None:
            with open(self.filename, 'rb') as f:
                dicoPickle = pickle.load(f)
            ListeTupleOK = dicoPickle['ListeTupleOK']
            for i in range(len(ListeTupleOK)):
                yield Param_PMM(*(ListeTupleOK[i]))
        else:
            yield none

if __name__ == '__main__':

    """
    python3 prg/tools/Param_PMM.py
    """

    racine   = ''
    repobase = './data'
    data_dir   = os.path.join(os.path.join(racine, repobase))
    
    ###################################################################
    # Utilisation avec un jeu de paramètres
    iParamPMM    = Generator_Param_PMM(paramsetnumber=0) 
    geniParamPMM = iParamPMM.getnextparams()
    aParam_PMM   = next(geniParamPMM)

    pp.pprint(aParam_PMM.get_A())
    print('HMM ? ', aParam_PMM.is_MatCov_HMM())
    print(aParam_PMM.get_abcde())
    print(aParam_PMM.get_Mu0().shape)
    print(aParam_PMM.get_Gamma0().shape)
    
    a, b, c, d, e = aParam_PMM.get_abcde()
    iParamHMM    = Generator_Param_PMM(param=(a, b, a*b*b, a*b, a*b))
    geniParamHMM = iParamHMM.getnextparams()
    aParam_HMM   = next(geniParamHMM)
    print(aParam_HMM)
    print('HMM ? ', aParam_HMM.is_MatCov_HMM())

    # ####################################################################
    # # Utilisation avec un générateur de paramètres (depuis données lues dans un fichier)

    # # Modele PMM avec generateur sur fichier de tuples
    # pickle_dir = os.path.join(data_dir, 'Pickle')
    # filename   = 'Acceptable_PMM_Param_5.pkl'
    # # filename   = 'Acceptable_PMM_Param_11.pkl'
    # # filename   = 'Acceptable_PMM_Param_21.pkl'

    # fullfilename = os.path.join(pickle_dir, filename)
    # iParamPMM    = Generator_Param_PMM(filename=fullfilename)
    # geniParamPMM = iParamPMM.getnextparams()
    # aParam_PMM   = next(geniParamPMM)
    # while aParam_PMM != None:

    #     #pp.pprint(aParam_PMM.get_A())
    #     print('HMM ? ', aParam_PMM.is_MatCov_HMM())

    #     # prochiane iteration
    #     aParam_PMM = next(geniParamPMM)

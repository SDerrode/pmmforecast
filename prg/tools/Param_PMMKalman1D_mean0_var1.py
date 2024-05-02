#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import sys
import path

# directory reach
directory = path.Path(__file__).abspath()
# setting path
sys.path.append(directory.parent.parent)

import typing

import numpy as np
import scipy as sc
from numpy import linalg as LA

import warnings
warnings.filterwarnings('error')

import pprint
pp = pprint.PrettyPrinter(width=40)

from settings.constantes    import EPS

# classe gérant la matrice de corrélation d'un PMM
# cas particulier de variances unités et de signaux 1D
class Param_PMMKalman1D_mean0_var1:

    def __init__(self, a: float, b: float, c: float, d: float, e: float, verbose: str =1) -> None:

        self.__a = a
        self.__b = b
        self.__c = c
        self.__d = d
        self.__e = e
        self.verbose = verbose
        
        # modele PMM
        self.__ModeleOK = self.__set_Gamma()
        self.__set_A_BBt()
        self.__set_initial_law()
        self.__set_noiseUV()

    def get_Gamma(self) -> np.ndarray:
        return self.__Gamma
    def get_A(self) -> np.ndarray:
        return self.__A
    def get_B(self) -> np.ndarray:
        return self.__B
    def get_BBt(self) -> np.ndarray:
        return self.__BBt
    def get_Mu0(self) -> np.ndarray:
        return self.__Mu0
    def get_Gamma0(self) -> np.ndarray:
        return self.__Gamma0
    def get_MuNoise(self) -> np.ndarray:
        return self.__MuNoise
    def get_GammaNoise(self) -> np.ndarray:
        return self.__GammaNoise
    
    # generatuer calculant la puissance kieme de la matrice A
    def powerAg(self, nb : int) -> np.ndarray:
        A = self.__A.copy()
        # print('A^1=', A)
        # input('A power')
        yield A
        for i in range(1, nb):
            A = A.dot(self.__A)
            # print('A^('+str(i+1)+')=',A)
            # print('A^('+str(i+1)+')=',np.linalg.matrix_power(self.__A, i+1))
            # input('A power')
            yield A

    def Psig(self, nb : int, PSI: np.array)->float :
        for i in range(0, nb):
            PSI = self.__A.dot(PSI.dot(np.transpose(self.__A))) + self.__BBt
            yield PSI[0, 0]

    def is_GammaOK(self):
        return self.__ModeleOK
    def is_MatCov_HMM(self) -> bool:
        return self.__check_if_HMM()
    def get_abcde_Str(self) -> str :
        return f'a={round(self.__Gamma[0,2],2)}, b={round(self.__Gamma[0,1],2)}, c={round(self.__Gamma[1,3],2)}, d={round(self.__Gamma[0,3],2)}, e={round(self.__Gamma[1,2], 2)}'
        
    def get_abcde_Gamma(self) -> tuple[float, float, float, float, float] :
        return self.__Gamma[0,2], self.__Gamma[0,1], self.__Gamma[1,3], self.__Gamma[0,3], self.__Gamma[1,2]

    def __set_Gamma(self) -> bool:
        self.__Gamma = np.array([[1., self.__b, self.__a, self.__d], [self.__b, 1., self.__e, self.__c], [self.__a, self.__e, 1., self.__b], [self.__d, self.__c, self.__b, 1.]])
        return self.__check_CovMatrix()
        # if not self.__check_CovMatrix():
            # print('Gamma matrix = ')
            # pp.pprint(self.__Gamma)
            # print('Gamma matrix is not a covariance matrix!')
            # exit(1)
            
    def __set_initial_law(self) -> None:
        self.__Mu0    = np.array([0., 0.])
        self.__Gamma0 = np.array([[1., self.__b], [self.__b, 1]])
    def __set_noiseUV(self) -> None:
        self.__MuNoise    = np.array([0., 0.])
        self.__GammaNoise = np.array([[1., 0.], [0., 1.]])

    def __set_A_BBt(self) -> None:
        if not self.__ModeleOK: return
        Q1 = np.array([[self.__a, self.__e],[self.__d, self.__c]])
        Q2 = np.array([[1., self.__b],[self.__b, 1.]])
        try:
            self.__A      = Q1.dot(sc.linalg.inv(Q2, check_finite=True))
        except LA.LinAlgError as inst: # singular matrix
            self.__ModeleOK = False
            return
            # print(type(inst))    # the exception type
            # print(inst.args)     # arguments stored in .args
            # print(inst)
            # input('attente')
        except Warning:
            self.__ModeleOK = False
            return
            # print('inv : Warning was raised as an exception!')
        self.__BBt    = Q2 - self.__A.dot(Q1.T)
        try:
            self.__B, err = sc.linalg.sqrtm(self.__BBt, disp=False)
            if err > EPS:
                self.__ModeleOK = False
            return
                # print('self.__BBt=', self.__BBt)
                # print('self.__B=', self.__B)
                # print('errestfloat=', errestfloat)
                # input('PB PB PB')
        except Warning:
            self.__ModeleOK = False
            return
            # print('sqrtm : Warning was raised as an exception!')
        

    def __check_if_HMM(self) -> bool:
        a, b, c, d, e = self.get_abcde_Gamma()
        if c != a*b*b: return False
        if d != a*b:   return False
        if e != a*b:   return False
        return True

    def __check_CovMatrix(self) -> bool:
        w, v = np.linalg.eig(self.__Gamma)
        if np.all(np.logical_not(np.iscomplex(w))) == False or np.all(w>0.) == False:
            return False
        return True

    def __repr__(self) -> str:
        S ='MatCov = ' + pp.pformat(self.__Gamma) + '\nA = ' + pp.pformat(self.__A) + '\nBBT = ' + pp.pformat(self.__BBt)
        return S


if __name__ == '__main__':

    verbose = 1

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
    
    # Paramètres erronés
    # a, b, c, d, e = 10, 0, 0, -3., 0
    
    Param_PMM_PMM = Param_PMMKalman1D_mean0_var1(a=a, b=b, c=c, d=d, e=e, verbose=verbose)
    print(Param_PMM_PMM)
    pp.pprint(Param_PMM_PMM.get_A())
    print('HMM ? ', Param_PMM_PMM.is_MatCov_HMM())
    print(Param_PMM_PMM.get_abcde_Gamma())
    print(Param_PMM_PMM.get_Mu0().shape)
    print(Param_PMM_PMM.get_Gamma0().shape)
    
    # Param_PMM_HMM = Param_PMMKalman1D_mean0_var1(a=a, b=b, c=a*b*b, d=a*b, e=a*b, verbose=verbose)
    # print(Param_PMM_HMM)
    # print('HMM ? ', Param_PMM_HMM.is_MatCov_HMM())
    
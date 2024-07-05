# test symbolic computation with sympy
import numpy as np
import scipy as sc
import sympy
# from sympy import Symbol
from sympy import *
init_printing(use_latex=True)

# travail pour la section 6.1

if __name__ == '__main__':
    
    # x, y, z = symbols('x, y, z')
    # A = Matrix([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    # b = Matrix([3, 6, 9])
    # print(linsolve((A, b), x, y, z))
    
    # LambdaMatrix = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    # BetaVector = np.array([3, 6, 9])
    # detLambdaMatrix = np.linalg.det(LambdaMatrix)
    # print('det = ', detLambdaMatrix)
    # Sol = sc.linalg.lstsq(LambdaMatrix, BetaVector)[0]
    # print('***Sol=', sc.linalg.lstsq(LambdaMatrix, BetaVector.T))
    # print('***Sol[0]=', Sol)
    # exit(1)
    
    a, b, c, d, e = symbols('a, b, c, d, e')
    #a, b, c, d, e = (0.1, 0.9, 0.6000000000000001, 0.30000000000000004, 0.30000000000000004) # PREDICTION
    # a, b, c, d, e = (0.5, 0.0, 0.5, 0.5, 0.5)                                                # PREDICTION
    # a, b, c, d, e = (0.1, 0.8, 0.9, 0.5, 0.5)                                                # PREDICTION
    # a, b, c, d, e = (0.9, 0.4, 0.9, 0.30000000000000004, 0.30000000000000004)                # PREDICTION
    # a, b, c, d, e = (0.8, 0.5, 0.9, 0.7000000000000001, 0.1)
    # a, b, c, d, e = (0.2, 0.5, 0.2, 0.9, 0.1)
    # a, b, c, d, e = (0.30000000000000004, 0.5, 0.30000000000000004, 0.8, 0.8)                # PREDICTION
    # a, b, c, d, e = (0.6000000000000001, 0.8, 0.9, 0.6000000000000001, 0.6000000000000001)   # PREDICTION
    # a, b, c, d, e = (0.9, 0.8, 0.9, 0.9, 0.9)                                                # PREDICTION
    # a, b, c, d, e = (0.30000000000000004, 0.9, 0.30000000000000004, 0.4, 0.4)                # PREDICTION
    # a, b, c, d, e = (0.6000000000000001, 0.9, 0.9, 0.7000000000000001, 0.7000000000000001)   # PREDICTION

    # termes alpha (matrice A)
    a1, a2, a3, a4 = symbols('a(1:5)')
    a1 = (a-b*e)/(1-b**2)
    a2 = (e-b*a)/(1-b**2)
    a3 = (d-b*c)/(1-b**2)
    a4 = (c-b*d)/(1-b**2)

    # termes beta (matrice BBt) et vecteur beta
    b1, b2, b3 = symbols('b(1:4)')
    b1 = 1-(a**2+e**2-2*a*b*e)  /(1-b**2)
    b3 = 1-(c**2+d**2-2*b*c*d)  /(1-b**2)
    b2 = b-(a*d+c*e-b*d*e-a*b*c)/(1-b**2)
    # b2 = sqrt(b1*b3)
    betaVect = Matrix([[b1], [b2], [b3]])
    print('betaVect=', betaVect)

    # matrice Lambda
    o = 1-a1**2
    p = -2*a1*a2
    q = -a2**2
    r = -a1*a3
    s = 1-a1*a4-a2*a3
    t = -a2*a4
    u = -a3**2
    v = -2*a3*a4
    w = 1-a4**2
    Lambda = Matrix([[o, p, q], [r, s, t], [u, v, w]])
    print('Lambda=', Lambda)
    detLambda = Lambda.det()
    print('det Lambda', detLambda)
    # exit(1)
    # résolution
    S, T, V = symbols('S, T, V')
    E       = linsolve((Lambda, betaVect), [S, T, V])
    # print('latex E=', latex(E))
    print('E=', E)

    # Travail sur les déterminants
    BBt    = Matrix([[b1, b2], [b2, b3]])
    detBBt = BBt.det()
    print('detLambda=', detLambda)
    print('BBt      =', BBt)
    print('detBBt   =', detBBt)
    print('simplify = ', simplify(factor(detBBt/detLambda)))
    


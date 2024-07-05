import sys, os
import math
import numpy as np
import path

# directory reach
directory = path.Path(__file__) #.absolute()
# setting path
sys.path.append(directory.parent.parent)

from settings.plot_settings import *

#########################################################################
# Calcul pour la section 4 du rapport personnel qui accompagne ce projet
#########################################################################


a, b, c, d, e = 0.6, 0.2, 0.8, 0.2, 0.4
Sigma1    = 1-b*b
alpha1_P  = (a-b*e)/(1-b*b)
alpha2_P  = (e-b*a)/(1-b*b)
alpha3_P  = (d-b*c)/(1-b*b)
alpha4_P  = (c-b*d)/(1-b*b)
 
alpha1_H  = a
alpha2_H  = 0
alpha3_H  = a*b
alpha4_H  = 0

Beta2_P   = b-(a*d+c*e-b*d*e-a*b*c)/(1-b*b)
Beta3_P   = 1-(c*c+d*d-2*b*c*d)/(1-b*b)

gamma11   = b
gamma22_H = b*(1-a**2*b**2)/(1-a**2*b**4)
gamma22_P = (b-c*e)/(c*c-1)

T1        = (e-b*a)/(1-b*b)
T3        = a*b*b
T4        = c
T12       = T1*(1-b*gamma11) - gamma22_P*T4 + gamma22_H*T3
# T12 = gamma22_P*(-alpha4_P-alpha3_P*gamma11)+alpha1_P*gamma11+alpha2_P - (gamma22_H*(-alpha4_H-alpha3_H*gamma11)+alpha1_H*gamma11+alpha2_H)

D1        = - (alpha1_P * alpha3_P * Sigma1 + Beta2_P)**2 / (alpha3_P * alpha3_P * Sigma1 + Beta3_P)
D2        = T12**2 + (gamma22_P-gamma22_H)**2 + 2*c*T12*(gamma22_P-gamma22_H)
D3        = (e-a*b)**2
D         = D1+D2-D3

print('D1=', D1)
print('D2=', D2)
print('D3=', D3)

print('D =', D)

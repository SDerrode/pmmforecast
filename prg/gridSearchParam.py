#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from itertools import product
import numpy  as np

import time
import tqdm
import tqdm.contrib

from   tools.Param_PMMKalman1D_mean0_var1 import Param_PMMKalman1D_mean0_var1

if __name__ == '__main__':

    # for i in tqdm.tqdm(range(10)):
    #     time.sleep(1)
    #-------------------------- PARSER d'OPTIONS -----------------------#
    # parser = argparse.ArgumentParser(description='PMM param grid search')
    
    #--------------------------- ALGORITHM ----------------------#

    # Paramètres des figures 2 et 3 du papier Escudier et al 2023
    a, b = 0.9, -0.2
    c, d, e = a*b*b, a*b, a*b-0.4
    
    start, stop, num = -1., 1., 41
    # start, stop, num = -1., 1., 21
    # start, stop, num = -1., 1., 5
    gridparam = np.linspace(start, stop, num=num, dtype=float)
    gridrange = range(0, num)
    prodCartGrid  = product(gridparam, repeat=5)
    prodCartRange = product(gridrange, repeat=5)
    
    

    PMMBoolArray = np.zeros(shape=(num, num, num, num, num), dtype=bool)
    
   
    for tup_abcde, tup_ind in  tqdm.contrib.tzip(prodCartGrid, prodCartRange, total=PMMBoolArray.size):
    # for tp_abcde, tup_ind in zip(tqdm.tqdm(prodCartGrid, total=PMMBoolArray.size), prodCartRange):
        Param_PMM = Param_PMMKalman1D_mean0_var1(*tup_abcde)
        PMMBoolArray[*tup_ind] = Param_PMM.is_GammaOK()
        # input('attente')

    # print('PMMBoolArray=', PMMBoolArray)
    # print('count PMMBoolArray=', PMMBoolArray.sum())
    # print('size PMMBoolArray=', PMMBoolArray.size)
    print('Percent of acceptable combination of parameters=', round(PMMBoolArray.sum()/PMMBoolArray.size*100., 1))

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import argparse
import pickle
import pprint
pp = pprint.PrettyPrinter(width=40)

# import matplotlib.pyplot as plt
# import numpy  as np
# import pandas as pd
# import xlsxwriter

from settings.plot_settings import *
from settings.constantes    import *

import tools.read_file         as rf


class Simul:

    def __init__(self, racine, repobase, verbose):

        self.data_dir = os.path.join(racine, repobase)
        self.repobase = repobase
        self.verbose  = verbose

        self.plot_dir = rf.set_dir(self.data_dir, 'Plot')
        # print('self.plot_dir=', self.plot_dir)


def uneExperience(Bundle, verbose=False):

    pass

    # On lance l'expérience
    # df_result, result_files, conf_matrix = Bundle.runTestSamples()
    # print(df_result.head())

   


if __name__ == '__main__':

    #-------------------------- PARSER d'OTPION -----------------------#
    parser = argparse.ArgumentParser(description='Simul data to forecast.')
    addParseToParser(parser, ['repobase'])
    args = parser.parse_args()

    racine   = './data'
    repobase = args.repobase
    verbose  = args.verbose
    if verbose>1 : print('args=', args)
    plot     = args.plot
    # if plot>0: PlotCM          = True
    # if plot>1: PlotEventResult = True
    
    
    #--------------------------- ALGORITHM ----------------------#

    # répertoire de données
    data_dir                  = os.path.join(racine, repobase)
    print('data_dir=', data_dir)
   
    # Main object for running the pipeline
    if verbose>0: print('CLASSIF CLASSIF CLASSIF.....')
    Bundle = Simul(racine, repobase,  verbose)

    # realise la classification
    uneExperience(Bundle, verbose=verbose)
    
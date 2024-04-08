#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import numpy as np

EPS = 1E-15

def addParseToParser(parser, listOptions):

    # options toujours disponibles
    parser.add_argument('--verbose', action='store', type=int, choices=range(0, 3), default=1, dest='verbose',
                help='set the verbose level (from 0 to 2)')
    parser.add_argument('--plot', action='store', type=int, choices=range(0, 4), default=1, dest='plot',
                help='set the graphic plot level (from 0-no plot to 3-sample individual plots)')

    for o in listOptions:
        
        if o == 'repobase':
            parser.add_argument('--repobase', action='store', default='./data', dest='repobase', 
                        help='set the base repo for data read/write.')
            continue
    
        if o == 'nbsamples':
            parser.add_argument('--nbsamples', action='store', type=int, default=100, dest='nbsamples',
                        help='set the number of sample to process (default : 100)')
        
        if o == 'indStartPredict':
            parser.add_argument('--indStartPredict', action='store', type=int, default=90, dest='indStartPredict',
                        help='set the index to start the prediction. Should be <= nbsamples (default : 90)')
        
        if o == 'nbExp':
            parser.add_argument('--nbExp', action='store', type=int, default=1, dest='nbExp',
                        help='set the number of sample to process (default : 1)')
            
        if o == 'saveFigures':
            parser.add_argument('--saveFigures', action='store_true', dest='saveFigures', 
                        help='Save figures on disk (else show them)')
            continue

        if o == 'without2sigma':
            parser.add_argument('--without2sigma', action='store_true', dest='without2sigma', 
                        help="Don't show confidence intervals on trajectory plots")
            continue
    
def execAndCheck(str):
    existStatus = os.system('python ' + str)
    if existStatus != 0: 
        print('----> PB dexecution de '+str)
        print('----> existStatus=', existStatus)
        exit(1)

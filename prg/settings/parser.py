#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import argparse

EPS = 1E-15

def addParseToParser(parser, listOptions):

    # options toujours disponibles
    parser.add_argument('--verbose', action='store', type=int, choices=range(0, 3), default=1, dest='verbose',
                help='set the verbose level (from 0 to 2)')
    parser.add_argument('--plot', action='store_true', dest='plot', 
                        help="Save plots on disk")

    for o in listOptions:

        if o == 'seuilPredict':
            parser.add_argument('--seuilPredict', action='store', type=float, default=0.01, dest='seuilPredict',
                        help='set the predict threshold (default:0.01)')
        
        if o == 'gridsamples':
            parser.add_argument('--gridsamples', action='store', type=int, default=0, dest='gridsamples',
                        help='set the number of grid samples (0, 5, 11, 21, 31, ... default:0)')
        
        if o == 'repobase':
            parser.add_argument('--repobase', action='store', default='./data', dest='repobase', 
                        help='set the base repo for data read/write.')
            continue
    
        if o == 'nbsamples':
            parser.add_argument('--nbsamples', action='store', type=int, default=100, dest='nbsamples',
                        help='set the number of sample to process (default : 100)')
        
        if o == 'indStartPredict':
            parser.add_argument('--indStartPredict', action='store', type=int, default=10, dest='indStartPredict',
                        help='set the index to start the prediction (default : 10)')
        
        if o == 'nbExp':
            parser.add_argument('--nbExp', action='store', type=int, default=1, dest='nbExp',
                        help='set the number of sample to process (default : 1)')

        if o == 'with2sigma':
            parser.add_argument('--with2sigma', action='store_true', dest='with2sigma', 
                        help="Don't show confidence intervals on trajectory plots")
            continue
    
def execAndCheck(str):
    existStatus = os.system('python ' + str)
    if existStatus != 0: 
        print('----> PB dexecution de '+str)
        print('----> existStatus=', existStatus)
        exit(1)

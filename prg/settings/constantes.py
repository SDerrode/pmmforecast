#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import numpy as np

def addParseToParser(parser, listOptions):

    # options toujours disponibles
    parser.add_argument('--verbose', action='store', type=int, choices=range(0, 3), default=1, dest='verbose',
                help='set the verbose level (from 0 to 2)')
    parser.add_argument('--plot', action='store', type=int, choices=range(0, 4), default=1, dest='plot',
                help='set the graphic plot level (from 0-no plot to 3-sample individual plots)')

    for o in listOptions:
        
        if o == 'repobase':
            parser.add_argument('--repobase', action='store', default='./', dest='repobase', 
                        help='set the base repo for data read/write.')
            continue
    
def execAndCheck(str):
    existStatus = os.system('python ' + str)
    if existStatus != 0: 
        print('----> PB dexecution de '+str)
        print('----> existStatus=', existStatus)
        exit(1)

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import re
import pprint
import math
import path
pp = pprint.PrettyPrinter(width=200)

import pickle
import shutil

# directory reach
directory = path.Path(__file__).abspath()
# setting path
sys.path.append(directory.parent.parent)

import pandas as pd
import numpy as np

from settings.plot_settings import *
from settings.constantes    import *


def set_dir(repo, file, destroy=False):
    directory = os.path.join(repo, file)
    if destroy and os.path.exists(directory):
        # input('on detruit '+ directory)
        shutil.rmtree(directory, ignore_errors=True)
    if not os.path.exists(directory):
        os.makedirs(directory)
    return directory

if __name__ == "__main__":
    
    print('RIEN RIEN RIEN')
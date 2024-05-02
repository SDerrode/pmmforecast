#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import path
import shutil

# directory reach
directory = path.Path(__file__) #.absolute()
# setting path
sys.path.append(directory.parent.parent)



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
import sys, os
import math
import numpy as np
import path

# directory reach
directory = path.Path(__file__) #.absolute()
# setting path
sys.path.append(directory.parent.parent)

from settings.plot_settings import *

#######################################################################
# Calcul pour l'Annexe 2 
#######################################################################

if __name__ == "__main__":
    
    sample=np.linspace(start=0.0, stop=1., num=30, endpoint=False)

    tabB = np.zeros(shape=(sample.shape[0]))
    
    # on cherche b tel que 
    a, c, e = 0.6, 0.3, 0.6
    for i, b in enumerate(sample):
        
        tabB[i] = (a*e+e*c-b*e*e-a*b*c)-b*(1-b*b)

    print('tabB=', tabB)

    fig, ax = plt.subplots(1, 1, figsize=(6, 2.5), facecolor=facecolor)
    ax.set_xlim([sample[0], sample[-1]])
    ax.plot(sample, tabB, alpha=0.3) #
    ax.axhline(0., 0, 1, color='k', linewidth=1, linestyle='dashed')
    # ax.axvline(0.272727272, 0, 1, color='k', linewidth=1, linestyle='dashed')
    # ax.axvline(0.715, 0, 1, color='k', linewidth=1, linestyle='dashed')
    # title       = r'Valeurs de $b$ donnant une VP nulle à $BBt$'
    fullnamefig = os.path.join('./prg/tests/', 'test.png')
    # ax.legend()
    # ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    plt.subplots_adjust(top=0.85)
    # plt.title(title, y=1.15, fontsize=BIGGER_SIZE)
    plt.savefig(fullnamefig, bbox_inches='tight', dpi=dpi, facecolor=facecolor)
    plt.close()
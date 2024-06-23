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
# Calcul pour l'Annexe 2 du rapport personnel qui accompagne ce projet
#######################################################################

if __name__ == "__main__":
    
    sample=np.linspace(start=0.0, stop=1., num=30, endpoint=False)

    tabQ = np.zeros(shape=(sample.shape[0]))
    for i, b in enumerate(sample):

        # a       = 0.36363636363636365
        # c, d, e = 0.6363636363636364, 0.18181818181818182, 0.9090909090909092
        # dans ce modèle, on s'attend à ce que la valeur 0.272727272 annule la courbe tracée sur le fichier testVPnlle.png, ce qui est bien le cas.
        a, c, d, e = 0.2, 0.2, 0.9, 0.1

        # R1 = (a*a+e*e-2*a*b*e)/(1-b*b)
        # R4 = (c*c+d*d-2*b*c*d)/(1-b*b)
        # R3 = (a*d+c*e-b*d*e-a*b*c)/(1-b*b)
        # R5 = R1*R4-(b*b-2*b*R3+R3*R3)
        # tabQ[i] = R5+1-R4-R1
        # print('tabQ[i]=', tabQ[i])
        
        # kif kif au signe près!
        beta_2 = b-(a*d+c*e-b*d*e-a*b*c)/(1-b*b)
        beta_1 = 1-(a*a+e*e-2*a*b*e)/(1-b*b)
        beta_3 = 1-(c*c+d*d-2*b*c*d)/(1-b*b)
        tabQ[i] = beta_2**2-beta_1*beta_3
        # print('tabQ[i]=', tabQ[i])
        

    print('tabQ=', tabQ)

    fig, ax = plt.subplots(1, 1, figsize=(6, 2.5), facecolor=facecolor)
    ax.set_xlim([sample[0], sample[-1]])
    ax.plot(sample, tabQ, label='b PMM', alpha=0.3)
    ax.axhline(0., 0, 1, color='k', linewidth=1, linestyle='dashed')
    ax.axvline(0.272727272, 0, 1, color='k', linewidth=1, linestyle='dashed')
    ax.axvline(0.715, 0, 1, color='k', linewidth=1, linestyle='dashed')
    title       = r'Valeurs de $b$ donnant une VP nulle à $BBt$'
    fullnamefig = os.path.join('./prg', 'testVPnulle.png')
    ax.legend()
    # ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    plt.subplots_adjust(top=0.85)
    plt.title(title, y=1.15, fontsize=BIGGER_SIZE)
    plt.savefig(fullnamefig, bbox_inches='tight', dpi=dpi, facecolor=facecolor)
    plt.close()
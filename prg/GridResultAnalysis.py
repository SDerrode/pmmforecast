import os
import sys
import path
import numpy as np

# directory reach and # setting path
directory = path.Path(__file__)
sys.path.append(directory.parent.parent)

# import typing
# import argparse
import pickle
import lzma

import pprint
pp = pprint.PrettyPrinter()

from settings.parser import EPS


# Ce programme relit les fichiers _lzma/listResultsThX_X_ pour en analyser le contenu.

class ThAnalysis:
    
    def __init__(self, racine, gridsamples, nbsamples, indStartPredict):
        self.racine      = racine
        self.gridsamples = gridsamples
        
        # On lit le dico pickle avec les résultats
        lzma_dir = os.path.normpath(os.path.join(racine, 'lzma'))
        filename = os.path.join(lzma_dir, f'listResultsTh_{gridsamples}_{nbsamples}_{indStartPredict}.lzma')
        try:
            with lzma.open(filename, 'rb') as handle:
                self.dictPickle = pickle.load(handle)
        except FileNotFoundError as exc:
            print(exc)
            exit(1)

        # print('len self.dictPickle=', len(self.dictPickle))
        # print('self.dictPickle[0] = ')
        # pp.pprint(self.dictPickle[0])
        
    def getListModelsPMM(self, listKeys):
        L = []
        for numExp, value in listKeys:
            L.append(self.dictPickle[numExp]['tupleParamPMM'])
        return L
    
    def getListParameter(self, listKeys, paramDict):
        L = []
        for numExp, value in listKeys:
            L.append(self.dictPickle[numExp][paramDict])
        return L

    def findModelsWithDetBBtZero(self):
        listKeysDetBBtZero = []
        for k, i in self.dictPickle.items():
            if i['det_BBt_PMM']<10*EPS:
                listKeysDetBBtZero.append((k, i['det_BBt_PMM']))
        return sorted(listKeysDetBBtZero, key=lambda x: x[1])

    def findModelsWithDetGammaZero(self):
        listKeysDetGammaZero = []
        for k, i in self.dictPickle.items():
            if i['det_GammaPMM']<10*EPS:
                listKeysDetGammaZero.append((k, i['det_GammaPMM']))
        return sorted(listKeysDetGammaZero, key=lambda x: x[1])

    def findModelsWithDetAZero(self):
        listKeysDetAZero = []
        for k, i in self.dictPickle.items():
            if i['det_A_PMM']<10*EPS:
                listKeysDetAZero.append((k, i['det_A_PMM']))
        return sorted(listKeysDetAZero, key=lambda x: x[1])

    def findModelsWithDetLambdaZero(self):
        listKeysDetLambdaZero = []
        for k, i in self.dictPickle.items():
            if i['det_LambdaPMM']<10*EPS:
                listKeysDetLambdaZero.append((k, i['det_LambdaPMM']))
        return sorted(listKeysDetLambdaZero, key=lambda x: x[1])
    
    def findModelsWithl1orl2Zero(self):
        listKeysl1orl2Zero = []
        for k, i in self.dictPickle.items():
            O, P, Q, delta, beta_3, alpha_1_2, alpha_3, l_1, l_2 = i['tupleLimFiltragePMM']
            if abs(l_1)<1E-7 or abs(l_2)<1E-7:
                listKeysl1orl2Zero.append((k, i['tupleLimFiltragePMM']))
        return listKeysl1orl2Zero
    
    def findModelsWithMSEFiltrageConstante(self):
        listKeysMSEFiltrageConstante = []
        for k, i in self.dictPickle.items():
            if i['Sigma12345Egal'] == True:
                listKeysMSEFiltrageConstante.append((k, i['Sigma12345Egal']))
        return listKeysMSEFiltrageConstante
    
    def findModelsWithZeroMSEInFiltering(self, seuil):
        listKeysZeroMSEInFiltering = []
        for k, i in self.dictPickle.items():
            if i['lastThFilterPMM']<seuil:
                listKeysZeroMSEInFiltering.append((k, i['lastThFilterPMM']))
        return sorted(listKeysZeroMSEInFiltering, key=lambda x: x[1])
    
    def findModelsWithNotOneMSEInPredicting(self, seuil):
        listKeysNotOneMSEInPredicting = []
        for k, i in self.dictPickle.items():
            if i['lastThPredictPMM']<seuil:
                print('i[lastThPredictPMM]=', i['lastThPredictPMM'])
                listKeysNotOneMSEInPredicting.append((k, i['lastThPredictPMM']))
        return sorted(listKeysNotOneMSEInPredicting, key=lambda x: x[1])

    # def findModelsWithPeaks(self):
    #     listKeysPeaksPMM = []
    #     listKeysPeaksHMM = []
    #     for k, i in self.dictPickle.items():
    #         if i['picPMM'] == True:
    #             listKeysPeaksPMM.append((k, True))
    #         if i['picHMM'] == True:
    #             listKeysPeaksHMM.append((k, True))
        
    #     return sorted(listKeysPeaksPMM), sorted(listKeysPeaksHMM)

if __name__ == '__main__':
    
    racine          = ''
    gridsamples     = 10  # 3, 4, 5, 10, 20
    nbsamples       = 20 #120 # 80 #120 #80 #80
    indStartPredict = 10 #30  # 40 #30 #40 #81
    
    aThAnalysis = ThAnalysis(racine, gridsamples, nbsamples, indStartPredict)

    ############## QUESTION #0 : Quels modèles PMM ont la particularité d'avoir det(BBt)=0
    print('\n######### Modèles with det(BBt) = 0')
    listKeysDetBBtZero = aThAnalysis.findModelsWithDetBBtZero()

    paramDict = 'det_BBt_PMM'
    listParameter_det_BBt_PMM = aThAnalysis.getListParameter(listKeysDetBBtZero, paramDict)
    print('\nlistParameter '+paramDict+'=', listParameter_det_BBt_PMM)
    
    # paramDict = 'det_GammaPMM'
    # listParameter_det_GammaPMM = aThAnalysis.getListParameter(listKeysDetBBtZero, paramDict)
    # print('\nlistParameter '+paramDict+'=', listParameter_det_GammaPMM)
    
    ListModelsPMM = aThAnalysis.getListModelsPMM(listKeysDetBBtZero)
    print('\nListModelsPMM=', ListModelsPMM)
    print('\nlen ListModelsPMM=', len(ListModelsPMM))
    input('attente')
    
    ############## QUESTION #1 : Quels modèles PMM ont la particularité d'avoir det(Gamma)=0
    # print('\n######### Modèles with det(Gamma) = 0')
    # listKeysDetGammaZero = aThAnalysis.findModelsWithDetGammaZero()

    # # paramDict = 'det_BBt_PMM'
    # # listParameter_det_BBt_PMM = aThAnalysis.getListParameter(listKeysDetGammaZero, paramDict)
    # # print('\nlistParameter '+paramDict+'=', listParameter_det_BBt_PMM)
    
    # paramDict = 'det_GammaPMM'
    # listParameter_det_GammaPMM = aThAnalysis.getListParameter(listKeysDetGammaZero, paramDict)
    # print('\nlistParameter '+paramDict+'=', listParameter_det_GammaPMM)
    
    # ListModelsPMM = aThAnalysis.getListModelsPMM(listKeysDetGammaZero)
    # print('\nListModelsPMM=', ListModelsPMM)
    # print('\nlen ListModelsPMM=', len(ListModelsPMM))
    # input('attente')
    
    ############# QUESTION #1 : Quels modèles PMM ont la particularité d'avoir det(A)=0
    print('\n######### Modèles with det(A) = 0')
    listKeysDetAZero = aThAnalysis.findModelsWithDetAZero()

    ListModelsPMM = aThAnalysis.getListModelsPMM(listKeysDetAZero)
    print('\nListModelsPMM=', ListModelsPMM)
    print('\nlen ListModelsPMM=', len(ListModelsPMM))
    input('attente')
    
    # ############## QUESTION #2 : Quels modèles PMM ont la particularité d'avoir det(Lambda)=0
    # print('\n######### Modèles with det(Lambda) = 0')
    # listKeysDetLambdaZero = aThAnalysis.findModelsWithDetLambdaZero()

    # paramDict = 'det_LambdaPMM'
    # listParameter_det_Lambda_PMM = aThAnalysis.getListParameter(listKeysDetLambdaZero, paramDict)
    # print('\nlistParameter '+paramDict+'=', listParameter_det_Lambda_PMM)
    
    # ListModelsPMM = aThAnalysis.getListModelsPMM(listKeysDetLambdaZero)
    # print('\nListModelsPMM=', ListModelsPMM)
    # print('\nlen ListModelsPMM=', len(ListModelsPMM))
    # input('attente')
    
    ############## QUESTION #2bis : Quels modèles PMM ont la particularité d'avoir l1 ou l2 nulle (eq 33)?
    # print('\n######### Modèles with l1 = 0 ou l2 = 0')
    # listKeysl1orl2Zero = aThAnalysis.findModelsWithl1orl2Zero()

    # paramDict = 'tupleLimFiltragePMM'
    # listParameter_l1orl2_PMM = aThAnalysis.getListParameter(listKeysl1orl2Zero, paramDict)
    # L=[]
    # for l in listParameter_l1orl2_PMM:
    #     L.append((round(l[0], 2), round(l[1], 2), round(l[2], 2), round(l[3], 2), round(l[4], 2), round(l[5], 2), round(l[6], 2), round(l[7], 2), round(l[8], 2)))
    # print('\nlistParameter '+paramDict+'=', listParameter_l1orl2_PMM)
    
    # ListModelsPMM = aThAnalysis.getListModelsPMM(listKeysl1orl2Zero)
    # print('\nListModelsPMM=', ListModelsPMM)
    # print('\nlen ListModelsPMM=', len(ListModelsPMM))
    # input('attente')
    
    ############## QUESTION #2ter : Quels modèles PMM ont la particularité d'avoir une MSE constante (eq. )?
    # print('\n######### Modèles with constant Sigma1 == Sigma2')
    # listKeysMSECste = aThAnalysis.findModelsWithMSEFiltrageConstante()

    # paramDict = 'tupleLimFiltragePMM'
    # listParameter_MSECste_PMM = aThAnalysis.getListParameter(listKeysMSECste, paramDict)
    # L=[]
    # for l in listParameter_MSECste_PMM:
    #     L.append((round(l[0], 2), round(l[1], 2), round(l[2], 2), round(l[3], 2), round(l[4], 2), round(l[5], 2)))
    # print('\nlistParameter '+paramDict+'=', listParameter_MSECste_PMM)
    
    # ListModelsPMM = aThAnalysis.getListModelsPMM(listKeysMSECste)
    # print('\nListModelsPMM=', ListModelsPMM)
    # print('\nlen ListModelsPMM=', len(ListModelsPMM))
    # input('attente')

    ############## QUESTION #3 : ANALYSE du FILTRE (lorsque MSE tend vers 0)
    # print('\n######### Modèles with MSE filtrage -> 0')
    # seuilZeroMSEInFiltering = 1E12*EPS
    # listKeysZeroMSEInFiltering = aThAnalysis.findModelsWithZeroMSEInFiltering(seuilZeroMSEInFiltering)
    
    # paramDict = 'det_BBt_PMM'
    # listParameter_det_BBt_PMM = aThAnalysis.getListParameter(listKeysZeroMSEInFiltering, paramDict)
    # print('\nlistParameter '+paramDict+'=', listParameter_det_BBt_PMM)
    
    # paramDict = 'det_GammaPMM'
    # listParameter_det_GammaPMM = aThAnalysis.getListParameter(listKeysZeroMSEInFiltering, paramDict)
    # print('\nlistParameter '+paramDict+'=', listParameter_det_GammaPMM)
    
    # ListModelsPMM = aThAnalysis.getListModelsPMM(listKeysZeroMSEInFiltering)
    # print('\nListModelsPMM=', ListModelsPMM)
    # print('\nlen ListModelsPMM=', len(ListModelsPMM))

    ############## QUESTION #4 : ANALYSE du PREDICTEUR (lorsque MSE ne tend pas vers 1)
    # print('\n######### Modèles with MSE prediction -> x, x != 1')
    # seuilNotOneMSEInPredicting    = 0.96
    # listKeysNotOneMSEInPredicting = aThAnalysis.findModelsWithNotOneMSEInPredicting(seuilNotOneMSEInPredicting)
    
    # paramDict = 'det_BBt_PMM'
    # listParameter_det_BBt_PMM = aThAnalysis.getListParameter(listKeysNotOneMSEInPredicting, paramDict)
    # sortedIndex = np.argsort(listParameter_det_BBt_PMM)
    # print('sortedIndex=', sortedIndex)
    # listParameter_det_BBt_PMM_sort = [listParameter_det_BBt_PMM[i] for i in sortedIndex]
    # print('\nlistParameter '+paramDict+'=', listParameter_det_BBt_PMM_sort)
    
    # paramDict = 'det_GammaPMM'
    # listParameter_det_GammaPMM = aThAnalysis.getListParameter(listKeysNotOneMSEInPredicting, paramDict)
    # listParameter_det_GammaPMM_sort = [listParameter_det_GammaPMM[i] for i in sortedIndex]
    # print('\nlistParameter '+paramDict+'=', listParameter_det_GammaPMM_sort)
    
    # ListModelsPMM = aThAnalysis.getListModelsPMM(listKeysNotOneMSEInPredicting)
    # ListModelsPMM_sort = [ListModelsPMM[i] for i in sortedIndex]
    # print('ListModelsPMM_sort=', ListModelsPMM_sort)
    # print('len ListModelsPMM_sort=', len(ListModelsPMM_sort))

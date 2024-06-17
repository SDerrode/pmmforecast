import os
import sys

# import typing
# import argparse
import pickle
import lzma

import pprint
pp = pprint.PrettyPrinter()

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

    def findModelsWithPeaks(self):
        listKeysPeaksPMM = []
        listKeysPeaksHMM = []
        
        for k, i in self.dictPickle.items():
            if i['picPMM'] == True:
                listKeysPeaksPMM.append((k, True))
            if i['picHMM'] == True:
                listKeysPeaksHMM.append((k, True))
        
        return sorted(listKeysPeaksPMM), sorted(listKeysPeaksHMM)

if __name__ == '__main__':
    
    racine          = ''
    gridsamples     = 10 # 3, 4, 5, 10, 20
    nbsamples       = 100
    indStartPredict = 20
    
    aThAnalysis = ThAnalysis(racine, gridsamples, nbsamples, indStartPredict)

    ############## QUESTION #2 : ANALYSE du FILTRE (lorsque MSE tend vers 0)
    # seuilZeroMSEInFiltering = 0.0002
    # listKeysZeroMSEInFiltering = aThAnalysis.findModelsWithZeroMSEInFiltering(seuilZeroMSEInFiltering)
    # # print('listKeysZeroMSEInFiltering=', listKeysZeroMSEInFiltering)
    # print('len listKeysZeroMSEInFiltering=', len(listKeysZeroMSEInFiltering))
    
    # # paramDict = 'eignormPMM_MatCov'
    # # listParameter_eignormPMM_MatCov = aThAnalysis.getListParameter(listKeysZeroMSEInFiltering, paramDict)
    # # print('listParameter '+paramDict+'=', listParameter_eignormPMM_MatCov)
    
    # paramDict = 'eignormPMM_BBt'
    # listParameter_eignormPMM_BBt = aThAnalysis.getListParameter(listKeysZeroMSEInFiltering, paramDict)
    # print('\nlistParameter '+paramDict+'=', listParameter_eignormPMM_BBt)
    
    # paramDict = 'eignormPMM_MatCov'
    # listParameter_eignormPMM_A = aThAnalysis.getListParameter(listKeysZeroMSEInFiltering, paramDict)
    # print('\nlistParameter '+paramDict+'=', listParameter_eignormPMM_A)
    
    # ListModelsPMM = aThAnalysis.getListModelsPMM(listKeysZeroMSEInFiltering)
    # print('\nListModelsPMM=', ListModelsPMM)
    # print('\nlen ListModelsPMM=', len(ListModelsPMM))

    ############## QUESTION #1 : ANALYSE du PREDICTEUR (lorsque MSE ne tend pas vers 1)
    seuilNotOneMSEInPredicting    = 0.98
    listKeysNotOneMSEInPredicting = aThAnalysis.findModelsWithNotOneMSEInPredicting(seuilNotOneMSEInPredicting)
    # print('listKeysNotOneMSEInPredicting=', listKeysNotOneMSEInPredicting)
    print('len listKeysNotOneMSEInPredicting=', len(listKeysNotOneMSEInPredicting))
    
    paramDict = 'eignormPMM_MatCov'
    listParameter_eignormPMM_MatCov = aThAnalysis.getListParameter(listKeysNotOneMSEInPredicting, paramDict)
    print('listParameter '+paramDict+'=', listParameter_eignormPMM_MatCov)
    
    paramDict = 'eignormPMM_BBt'
    listParameter_eignormPMM_BBt = aThAnalysis.getListParameter(listKeysNotOneMSEInPredicting, paramDict)
    print('listParameter '+paramDict+'=', listParameter_eignormPMM_BBt)
    
    ListModelsPMM = aThAnalysis.getListModelsPMM(listKeysNotOneMSEInPredicting)
    print('ListModelsPMM=', ListModelsPMM)
    print('len ListModelsPMM=', len(ListModelsPMM))
    
    ############## QUESTION #3 : PRESENCE D'UN PIC AU DEBUT DE LA PREDICTION
    # listKeysPeaksPMM, listKeysPeaksHMM = aThAnalysis.findModelsWithPeaks()
    
    # # Pour PMM
    # print('PMM PMM PMM PMM PMM PMM PMM PMM PMM PMM')
    # print('listKeysPeaksPMM=', listKeysPeaksPMM)
    # paramDict = 'eignormPMM_MatCov'
    # listParameter_eignormPMM_MatCov = aThAnalysis.getListParameter(listKeysPeaksPMM, paramDict)
    # print('listParameter '+paramDict+'=', listParameter_eignormPMM_MatCov)
    # paramDict = 'eignormPMM_BBt'
    # listParameter_eignormPMM_BBt = aThAnalysis.getListParameter(listKeysPeaksPMM, paramDict)
    # print('listParameter '+paramDict+'=', listParameter_eignormPMM_BBt)
    # ListModelsPMM = aThAnalysis.getListModelsPMM(listKeysPeaksPMM)
    # print('ListModelsPMM=', ListModelsPMM)
    # print('len ListModelsPMM=', len(ListModelsPMM))
    
    # # Pour HMM
    # print('HMM HMM HMM HMM HMM HMM HMM HMM HMM HMM')
    # print('listKeysPeaksHMM=', listKeysPeaksHMM)
    # paramDict = 'eignormPMM_MatCov'
    # listParameter_eignormPMM_MatCov = aThAnalysis.getListParameter(listKeysPeaksHMM, paramDict)
    # print('listParameter '+paramDict+'=', listParameter_eignormPMM_MatCov)
    # paramDict = 'eignormPMM_BBt'
    # listParameter_eignormPMM_BBt = aThAnalysis.getListParameter(listKeysPeaksHMM, paramDict)
    # print('listParameter '+paramDict+'=', listParameter_eignormPMM_BBt)
    # ListModelsPMM = aThAnalysis.getListModelsPMM(listKeysPeaksHMM)
    # print('ListModelsPMM=', ListModelsPMM)
    # print('len ListModelsPMM=', len(ListModelsPMM))

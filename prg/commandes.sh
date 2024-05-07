python prg/PMM_Predict1D.py  --nbsamples 6 --indStartPredict 40 --verbose 0 --nbExp 1 --plot

python prg/PMM_Predict1D.py  --nbsamples 6 --indStartPredict 40 --verbose 0 --nbExp 60000 --plot
python prg/ThMSEError_PMM.py --nbsamples 6 --indStartPredict 40 --plot

python prg/PMM_Predict1D.py  --nbsamples 80 --indStartPredict 40 --plot --verbose 0 --nbExp 100000
python prg/ThMSEError_PMM.py --nbsamples 80 --indStartPredict 40 --plot --seuilPredict 0.01

python prg/ThMSEError_PMM.py --nbsamples 80 --indStartPredict 40 --plot --gridsamples 5 --seuilPredict 0.05

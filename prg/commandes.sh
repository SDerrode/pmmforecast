
python prg/PMM_Predict1D.py  --nbsamples 500 --indStartPredict 501 --plot --verbose 0 --nbExp 10000
python prg/ThMSEError_PMM.py --nbsamples 500 --indStartPredict 501 --plot --seuilPredict 0.01

python prg/ThMSEError_PMM.py --nbsamples 500 --indStartPredict 501 --gridsamples 10 --seuilPredict 0.01
python prg/ThMSEError_PMM.py --nbsamples 80 --indStartPredict 40 --gridsamples 10 --seuilPredict 0.01
python prg/PMM_Predict1D.py  --nbsamples 80 --indStartPredict 30 --plot --verbose 0 --nbExp 100000
python prg/ThMSEError_PMM.py --nbsamples 200 --indStartPredict 30 --plot --seuilPredict 0.01

python prg/PMM_Predict1D.py  --nbsamples 500 --indStartPredict 501 --plot --verbose 0 --nbExp 100000
python prg/ThMSEError_PMM.py --nbsamples 400 --indStartPredict 401 --plot --seuilPredict 0.01
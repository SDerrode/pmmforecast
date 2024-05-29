
python prg/PMM_Predict1D.py  --nbsamples 70 --indStartPredict 250 --plot --verbose 0 --nbExp 100000
python prg/ThMSEError_PMM.py --nbsamples 70 --indStartPredict 250 --plot --seuilPredict 0.01

python prg/ThMSEError_PMM.py --nbsamples 80 --indStartPredict 40 --plot --gridsamples 5 --seuilPredict 0.01
python prg/ThMSEError_PMM.py --nbsamples 200 --indStartPredict 250 --plot --gridsamples 10 --seuilPredict 0.01


python prg/PMM_Predict1D.py  --nbsamples 160 --indStartPredict 200 --plot --verbose 0 --nbExp 100000
python prg/ThMSEError_PMM.py --nbsamples 160 --indStartPredict 200 --plot --seuilPredict 0.01

python prg/PMM_Predict1D.py  --nbsamples 300 --indStartPredict 160 --plot --verbose 0 --nbExp 100000
python prg/ThMSEError_PMM.py --nbsamples 300 --indStartPredict 160 --plot --seuilPredict 0.01

python prg/PMM_Predict1D.py  --nbsamples 10 --indStartPredict 5 --plot --verbose 0 --nbExp 100000
python prg/ThMSEError_PMM.py --nbsamples 10 --indStartPredict 5 --plot --seuilPredict 0.01

python prg/ThMSEError_PMM.py --nbsamples 10000 --indStartPredict 10005 --plot --seuilPredict 0.01


python prg/PMM_Predict1D.py  --nbsamples 500 --indStartPredict 40 --plot --verbose 0 --nbExp 10000
python prg/ThMSEError_PMM.py --nbsamples 500 --indStartPredict 40 --plot --seuilPredict 0.01


python prg/ThMSEError_PMM.py --nbsamples 80 --indStartPredict 40 --plot --gridsamples 3 --seuilPredict 0.01
python prg/PMM_Predict1D.py  --nbsamples 80 --indStartPredict 40 --plot --verbose 0 --nbExp 100000
python prg/ThMSEError_PMM.py --nbsamples 80 --indStartPredict 40 --plot --seuilPredict 0.01


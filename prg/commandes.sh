
python prg/PMM_Predict1D.py  --nbsamples 500 --indStartPredict 501 --plot --verbose 0 --nbExp 10000
python prg/PMM_ThMSEError.py --nbsamples 500 --indStartPredict 501 --plot --seuilPredict 0.01

python prg/PMM_ThMSEError.py --nbsamples 60  --indStartPredict 61 --gridsamples 10 --seuilPredict 0.01
python prg/PMM_Predict1D.py  --nbsamples 150  --indStartPredict 50 --plot --verbose 0 --nbExp 100000
python prg/PMM_ThMSEError.py --nbsamples 60  --indStartPredict 61 --plot --seuilPredict 0.01

python prg/PMM_Predict1D.py  --nbsamples 80 --indStartPredict 40 --plot --verbose 0 --nbExp 100000
python prg/PMM_ThMSEError.py --nbsamples 80 --indStartPredict 40 --plot --seuilPredict 0.01

python prg/PMM_ThMSEError.py --nbsamples 20  --indStartPredict 10 --gridsamples 10 --seuilPredict 0.01


python prg/PMM_Predict1D.py  --nbsamples 6 --indStartPredict 40 --verbose 0 --nbExp 1 --plot

python prg/PMM_Predict1D.py  --nbsamples 6 --indStartPredict 40 --verbose 0 --nbExp 60000 --plot
python prg/ThMSEError_PMM.py --nbsamples 6 --indStartPredict 40 --plot


python prg/PMM_Predict1D.py  --nbsamples 10 --indStartPredict 0 --verbose 0 --nbExp 60000 --plot --with2sigma
python prg/ThMSEError_PMM.py --nbsamples 10 --indStartPredict 0 --plot --with2sigma

python prg/PMM_Predict1D.py --nbsamples 10 --indStartPredict 0 --verbose 2 --nbExp 1 --plot --with2sigma
python prg/PMM_Predict1D.py --nbsamples 10 --indStartPredict 0 --verbose 0 --nbExp 500 --with2sigma
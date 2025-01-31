# MarkovForecasting

Implementation des algorithmes proposés dans:

> _Marc Escudier, Ikram Abdelkefi, Clément Fernandes, Wojciech Pieczynski. **Forecasting with pairwise Gaussian Markov models**. 8th IEEE, Int. Conf on Mathematics and Computers in Sciences and Industry (CMCSI 23), Oct. 2023, Athènes, Greece. ⟨10.1109/MCSI60294.2023.00009⟩._

## Programmes

- le programme `PMM_Simul1D.py` simule des données selon le modèle PMM 1D (avec moyennes nulles et variances unités).

- le programme `PMM_Filter1D.py` simule des données et les filtre selon le modèle PMM 1D (avec moyennes nulles et variances unités).

- le programme `PMM_Predict1D.py` simule des données, les filtre jusqu'à un certain instant, puis les prédit, selon le modèle PMM 1D (avec moyennes nulles et variances unités).

- Le programme `prg/ThErrorForecasting.py` reproduit les courbes d'erreur théorique de prédiction et les compare aux résultats de `PMM_Predict1D.py`.


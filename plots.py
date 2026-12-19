from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay

out = Path(__file__).resolve().parent/'outputs'
df = pd.read_csv(out/'test.csv')
fig,ax = plt.subplots(1,2,figsize=(11,5),layout='constrained')
ConfusionMatrixDisplay.from_predictions(df.label,df.prediction,display_labels=['Chat','Chien'],
    ax=ax[0],cmap='BuGn',colorbar=False)
ax[0].set(xlabel='Prédiction',ylabel='Classe réelle',title='Test officiel · 3 669 photos')
RocCurveDisplay.from_predictions(df.label,df.score,ax=ax[1],name='SVM')
ax[1].plot([0,1],[0,1],'--',color='gray')
ax[1].set(xlabel='Taux de faux positifs',ylabel='Taux de vrais positifs',title='Courbe ROC · Chien positif')
fig.savefig(out/'test.png',dpi=160)

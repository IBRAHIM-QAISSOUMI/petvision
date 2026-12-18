# PetVision — Chat ou chien ?

Ce projet utilise des méthodes classiques sur Oxford-IIIT Pet. Pour la démo, ouvrir PowerShell et lancer le modèle déjà entraîné.

```powershell
Set-Location F:\PetVision
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

Choisir une photo dans `data\raw\images`. Exemples vérifiés avec le widget Streamlit sur les images de test :

- `Abyssinian_54.jpg` donne Chat et `american_bulldog_207.jpg` donne Chien.
- Le modèle se trompe sur `Abyssinian_201.jpg` et `american_bulldog_203.jpg`. Il choisit toujours entre deux espèces, même pour une photo sans animal.

Arrêter avec Ctrl+C. Pour reproduire les résultats avec le venv existant (Python 3.15), exécuter dans le même dossier :

```powershell
.\.venv\Scripts\python.exe src\dataset.py
.\.venv\Scripts\python.exe analyse.py
.\.venv\Scripts\python.exe train.py
```

## Explication pour la soutenance

1. **Données.** Je vérifie les identifiants et les étiquettes des fichiers officiels trainval.txt et test.txt avec list.txt. Les groupes sont disjoints. Les 41 photos sans étiquette restent sur le disque et sont ignorées. Les 7 349 images annotées sont utilisées. OpenCV signale quelques anomalies JPEG mais arrive à les lire.
2. **Exploration.** Dans `outputs`, ouvrir especes.png, dimensions.png et exemples.png. On observe plus de chiens que de chats et des tailles variables dans les 3 680 images d’entraînement.
3. **Description.** Je redimensionne chaque photo à 64 × 64 pixels. HOG mesure les directions des contours en niveaux de gris (324 valeurs). J’essaie aussi 48 valeurs de couleur en plus, avec 16 cases par canal de teinte, saturation et luminosité. La standardisation est apprise uniquement sur les images servant à ajuster le modèle.
4. **Comparaison.** Avec la graine 42, je garde les proportions de chaque espèce dans les 2 944 images d’apprentissage et les 736 de validation. Je compare régression logistique, SVM, KNN et forêt aléatoire avec les deux descriptions. Je choisis la meilleure aire sous la courbe ROC sur la validation (roc_validation.png). Le SVM avec couleurs atteint 0,8535 contre 0,8387 sans couleurs.
5. **Évaluation.** Je réentraîne le gagnant sur les 3 680 photos puis je le teste sur les 3 669 autres. Le modèle classe correctement 76,48 % des photos. Parmi les prédictions « chien », 84,00 % sont correctes (précision). Le modèle retrouve 80,65 % des chiens (rappel). La courbe ROC montre le compromis entre détection et fausses alertes selon le seuil. Son aire vaut 0,8273 (0,5 pour le hasard).
6. **Démo.** Le fichier `models\petvision.joblib` contient la préparation, la standardisation, le classifieur et les noms des classes. L’application utilise directement cet ensemble. Conserver le dossier src avec le modèle.

Les mesures détaillées se trouvent dans `outputs\metrics.json`. Voir aussi roc_test.png et confusion.png (lignes = vraies classes, colonnes = prédictions).

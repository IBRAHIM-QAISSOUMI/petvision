# PetVision V1 optimisée en machine learning classique

## Démonstration locale

Depuis la racine du dépôt avec Python 3.15, installer les dépendances une première fois. Pour les lancements suivants, conserver la variable $py et relancer la dernière commande. Dans PowerShell, ouvrir http://127.0.0.1:8509 après le démarrage. Arrêter avec Ctrl+C.

```powershell
python -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements.txt
& $py -B -m streamlit run app.py
```

Le modèle est déjà entraîné. La page Tailwind utilise des fichiers locaux et accepte les JPG et PNG. La prédiction sur fichier fonctionne sans dataset. Pour les exemples, le test automatisé et le réentraînement, placer images/ et annotations/ de Oxford-IIIT Pet dans data/raw/ ou définir $env:PETVISION_DATA avec le chemin du dossier contenant ces deux répertoires. Le modèle choisit toujours Chat ou Chien, même si la photo ne montre aucun des deux. L'accuracy globale ne donne pas la probabilité de réussite sur une photo particulière.

## Comment expliquer le modèle

- La V1 décrit chaque image en 64 × 64 par 324 valeurs HOG (directions des contours) et 48 valeurs HSV (répartition des couleurs). On conserve cette vue et on ajoute une seconde vue des deux tiers centraux pour limiter le poids du décor.
- LBP compare les pixels à leurs voisins à trois distances. On compte les motifs de texture sur toute la vue grise de 128 × 128 et dans quatre zones. Cela décrit par exemple le pelage, mais aussi les textures du fond.
- Une variante ajoute HOG avec des cellules plus fines sur une grille de 48 × 48. Chaque bloc est standardisé sur le pli d'apprentissage et pondéré selon sa taille et le poids choisi.
- Pour chaque paire de photos, on moyenne les similarités RBF des quatre combinaisons entre vues normales et réfléchies. Les reflets restent avec leur original. Le SVM pondère les classes pour tenir compte des chiens plus nombreux. C règle le coût des erreurs et gamma contrôle la sensibilité aux différences entre photos. Un score supérieur ou égal au seuil donne Chien.
- Le fichier models/petvision.joblib contient les étiquettes, le réglage, le normaliseur, les vecteurs supports, leurs coefficients et la constante. Le code dans src/descriptors.py et src/optimized.py est commun à la démo et au test.

## Sélection sur trainval uniquement

Oxford-IIIT Pet, 3 680 photos, trois plis stratifiés mélangés avec graine 42. Les 41 fichiers sans étiquette sont ignorés. Chaque photo est prédite une fois par réglage sans participer à l'apprentissage correspondant. La sélection utilise les prédictions réunies des trois plis.

| Étape | Accuracy en validation |
|---|---:|
| V1 reproduite, C = 1 | 76,55 % |
| C = 4 | 77,31 % |
| + centre | 77,77 % |
| + miroir | 78,45 % |
| + LBP | 82,12 % |
| + HOG fin | 82,26 % |
| Même ensemble avec poids LBP triplé | 81,58 % |

Dans ce tableau, gamma vaut 1 après normalisation des blocs et le seuil vaut 0. Les lignes suivent des ajouts successifs sauf la dernière qui modifie le poids. Le gain le plus marqué vient des textures dans cette comparaison.

compare.py évalue 120 combinaisons incluant les seuils puis 36 supplémentaires autour des deux variantes avec textures. Le choix maximise l'accuracy en limitant la baisse de la moyenne des rappels à un point et celle du rappel Chat à deux points par rapport à V1 en validation. À égalité, priorité à la moyenne des rappels, puis à l'AUC puis au seuil le plus proche de zéro. La validation sert au choix et peut donc être optimiste.

## Résultat retenu

Les trois blocs de même poids (image entière, centre, LBP) donnent 1 629 valeurs par orientation. Le modèle utilise le miroir, C = 20, gamma = 1 et un seuil de 0,05. HOG fin n'est pas retenu. En validation, 3 037 bonnes réponses sur 3 680 donnent 82,53 % et une AUC de 0,881698.

Après réentraînement sur les 3 680 images, le modèle rechargé a été évalué une fois sur le test officiel.

| Mesure test | V1 | V1 optimisée |
|---|---:|---:|
| Bonnes réponses | 2 806 | 3 005 |
| Accuracy | 76,48 % | 81,90 % |
| Précision Chien | 84,00 % | 86,29 % |
| Rappel Chien | 80,65 % | 87,13 % |
| Rappel Chat | 67,71 % | 70,92 % |
| AUC | 0,827336 | 0,885185 |

Sur 1 183 chats, 839 sont reconnus et 344 sont classés Chien. Sur 2 486 chiens, 2 166 sont reconnus et 320 sont classés Chat. Le modèle gagne 199 bonnes réponses, soit 5,42 points. Le rappel Chat reste inférieur au rappel Chien. La moyenne des deux rappels vaut 79,02 %.

## Reproduire les calculs

Depuis le même dossier PowerShell, avec la variable $py définie plus haut. Ces commandes régénèrent les fichiers de cette copie. Le cache se crée au besoin à partir des images de data/raw. Ne pas utiliser le test pour changer les réglages.

```powershell
& $py -B compare.py
& $py -B train.py
& $py -B plots.py
& $py -B smoke_test.py
```

Le dernier script nécessite le port 8509 libre. Il démarre un serveur temporaire, contrôle sa santé et vérifie séparément avec AppTest deux vrais fichiers et un faux JPEG. Le script de test arrête son propre serveur à la fin.

- outputs/cv.json contient les réglages et résultats de validation.
- outputs/selection.json conserve le choix avant test.
- outputs/metrics.json et outputs/test.csv détaillent le résultat global et les prédictions individuelles (0 pour Chat, 1 pour Chien).
- outputs/test.png montre la matrice de confusion et la courbe ROC.

Le test officiel avait déjà servi de référence pour des versions antérieures. Il mesure la performance sur Oxford et ne garantit pas la même précision pour des photos prises ailleurs. Cette recherche limitée ne prouve pas un maximum théorique.

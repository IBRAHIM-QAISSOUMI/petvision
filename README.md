# PetVision · React + FastAPI

## Démo locale

Dans PowerShell, depuis la racine, lancer `.\start.cmd` puis ouvrir http://127.0.0.1:8000. Ctrl+C arrête le serveur. La démo sert le build de React depuis FastAPI. Aucun transfert vers un service externe. Ne pas exposer ce serveur de démonstration sur Internet.

## Installation après clonage

Utiliser Python 3.15 et Node 26 comme sur la machine de développement.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
npm.cmd --prefix frontend ci
npm.cmd --prefix frontend run build
.\start.cmd
```

Le lanceur privilégie .venv puis accepte le Python de PetVision voisin avec les dépendances FastAPI locales dans .deps. Pour développer avec rechargement, garder le serveur actif et lancer `npm.cmd --prefix frontend run dev` dans un autre terminal. Ouvrir http://127.0.0.1:5173. Reconstruire le build après modification pour le port 8000.

## Organisation

- frontend/src contient React et Tailwind. Historique en mémoire limité à douze images par onglet. Les photos disparaissent de la page après rechargement.
- api/main.py charge le SVM et sert GET /api/info, GET /api/example/{index} et POST /api/predict (champ multipart file, JPG ou PNG, 10 Mo, 24 mégapixels). Documentation interactive sur /docs.
- model contient le code, le fichier models/petvision.joblib et les résultats dans outputs. Ne charger que des modèles de confiance.
- Les exemples utilisent les images locales de Oxford-IIIT Pet. Placer images et annotations sous data/raw ou définir PETVISION_DATA. À défaut, le dossier voisin PetVision/data/raw est utilisé si disponible. La prédiction sur fichier fonctionne sans dataset.

## Modèle et résultats

## Comment expliquer le modèle

- La V1 décrit chaque image en 64 × 64 par 324 valeurs HOG (directions des contours) et 48 valeurs HSV (répartition des couleurs). On conserve cette vue et on ajoute une seconde vue des deux tiers centraux pour limiter le poids du décor.
- LBP compare les pixels à leurs voisins à trois distances. On compte les motifs de texture sur toute la vue grise de 128 × 128 et dans quatre zones. Cela décrit par exemple le pelage, mais aussi les textures du fond.
- Une variante ajoute HOG avec des cellules plus fines sur une grille de 48 × 48. Chaque bloc est standardisé sur le pli d'apprentissage et pondéré selon sa taille et le poids choisi.
- Pour chaque paire de photos, on moyenne les similarités RBF des quatre combinaisons entre vues normales et réfléchies. Les reflets restent avec leur original. Le SVM pondère les classes pour tenir compte des chiens plus nombreux. C règle le coût des erreurs et gamma contrôle la sensibilité aux différences entre photos. Un score supérieur ou égal au seuil donne Chien.
- Le fichier model/models/petvision.joblib contient les étiquettes, le réglage, le normaliseur, les vecteurs supports, leurs coefficients et la constante. Le code dans model/src/descriptors.py et model/src/optimized.py est commun à la démo et au test.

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


Pour reproduire les calculs avec le dataset et les dépendances installées, lancer depuis model les scripts compare.py, train.py puis plots.py. Ces scripts régénèrent les résultats et remplacent le modèle. Le test Oxford a déjà servi de référence aux versions précédentes.

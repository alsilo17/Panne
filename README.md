# Détecter les pannes de machines au son, avec une probabilité fiable

Équipe : Rémi Flachaire, Enzo Garrido, Allan Silvera.

**En bref.** On détecte des pannes de machines industrielles à partir de leur son, en
n'ayant que des enregistrements de machines **normales** pour apprendre. Nous comparons
deux modèles : un autoencodeur, qui reproduit le baseline officiel DCASE, et un modèle
audio pré-entraîné (AST) suivi d'un plus proche voisin. Nous transformons ensuite le
score d'anomalie en une **probabilité de panne calibrée**.

| | Valve | Fan |
|---|---|---|
| Autoencodeur (baseline) | 0,56 | 0,48 |
| **AST + kNN** (sans entraînement) | **0,77** | 0,50 |

*Valeurs : moyenne harmonique des AUC/pAUC (0,5 = hasard, 1 = parfait).* Sur valve, le
modèle pré-entraîné gagne nettement. Sur fan, aucun des deux modèles ne fait mieux que le
hasard (détail plus bas). La calibration ramène l'erreur de calibration (ECE) de 0,15–0,22
à 0,01–0,06.

---

## 1. Le problème

En maintenance prédictive, on veut repérer une machine qui commence à défaillir avant
la panne franche. Le son est un capteur peu coûteux : un micro suffit. Deux difficultés
rendent la tâche dure :

- **Il n'y a pas d'exemples de pannes pour apprendre.** Les pannes sont rares et variées,
  donc on ne peut pas entraîner un classifieur « normal / panne ». On apprend uniquement
  à quoi ressemble le normal, et tout écart devient suspect : c'est la **détection
  d'anomalies non supervisée**.
- **Les conditions changent.** Une même machine peut tourner à une autre vitesse ou dans
  un autre bruit ambiant. Les données DCASE fournissent 990 sons normaux dans les
  conditions habituelles (domaine **source**) et seulement **10** dans les nouvelles
  conditions (domaine **target**).

Notre angle : un opérateur ne sait pas quoi faire d'un « score de 8,3 ». Il lui faut
« 85 % de chances de panne », et que ce 85 % soit **vrai** (calibré).

## 2. Démarche : comment on a cheminé

1. **Choix des données.** Le jeu MIMII pèse 7 à 11 Go **par fichier**. Nous avons pris le
   jeu de développement **DCASE 2025 Task 2** : 260 à 450 Mo par machine, avec un protocole
   d'évaluation standard et des résultats officiels auxquels nous comparer. Nous avons
   commencé par une seule machine (fan) pour limiter le stockage.
2. **Reproduire le baseline officiel.** Nous avons repris l'autoencodeur du baseline DCASE
   (mêmes features, même architecture). Sur fan, nous retrouvons les chiffres officiels
   (AUC source 70,6 vs 71,0 publié), ce qui valide notre pipeline. Constat : l'AUC
   target vaut 0,36, **pire que le hasard**. Le modèle confond « nouvelles conditions »
   et « panne ».
3. **Un modèle pré-entraîné à la place.** Plutôt qu'entraîner un réseau sur 1 000 clips,
   nous avons utilisé AST, un transformer audio pré-entraîné sur AudioSet (2 millions de
   sons), comme extracteur de caractéristiques. Le score est la distance au son normal le
   plus proche, **sans aucun entraînement**.
4. **Fan résiste.** Sur fan, AST + kNN reste au niveau du hasard (0,50). Nous avons testé
   les 13 couches d'AST (et leur moyenne), plusieurs k et une normalisation par domaine
   (56 réglages, `explore_ast.py`). Certains réglages montent à 0,59 sur fan, mais nous les
   avons trouvés en regardant le jeu de test : les retenir reviendrait à tricher.
5. **Une 2ᵉ machine pour rester honnêtes.** Nous avons ajouté **valve** (262 Mo). Un réglage
   n'est crédible que s'il tient sur les deux machines. Le meilleur réglage sur fan
   s'effondre sur valve (0,46). Nous gardons donc le réglage fixé **avant** de voir les
   résultats : dernière couche, k = 1. Sur valve, il donne 0,77.
6. **Calibration.** Le score devient une probabilité grâce à quelques pannes étiquetées
   (Platt, isotonic). La qualité est mesurée par l'ECE et le score de Brier.

## 3. Données

[DCASE 2025 Task 2](https://dcase.community/challenge2025/task-first-shot-unsupervised-anomalous-sound-detection-for-machine-condition-monitoring),
jeu de développement ([Zenodo 15097779](https://zenodo.org/records/15097779)). Clips de
10 s à 16 kHz.

| Machine | Entraînement (normaux uniquement) | Test |
|---|---|---|
| fan, valve | 1 000 clips : 990 source + 10 target | 200 clips : 100 normaux + 100 pannes, moitié source / moitié target |

L'audio n'est **jamais commité** : `download.py` le télécharge et vérifie le MD5. Le zip
n'est même pas décompressé, `data.py` lit les `.wav` directement dedans.

## 4. Méthodes

### Modèle 1 : autoencodeur (baseline DCASE), `train_ae.py`

- **Entrée** : spectrogramme log-mel (128 bandes), découpé en fenêtres de 5 trames, soit
  un vecteur de 640 valeurs.
- **Réseau** : 640 → 128 ×4 → **8** → 128 ×4 → 640, entraîné 100 époques à reconstruire
  les sons normaux.
- **Score** : erreur de reconstruction moyenne. Un son jamais vu (une panne) se reconstruit
  mal, donc son score est élevé.

### Modèle 2 : AST + plus proche voisin, `embed_knn.py`

- **AST** (`MIT/ast-finetuned-audioset-10-10-0.4593`, Hugging Face) transforme chaque clip
  en un vecteur de 768 dimensions : moyenne des tokens de la dernière couche.
- **Score** = distance cosinus au son normal d'entraînement le plus proche. On la calcule
  séparément vs source et vs target et on garde le minimum, pour qu'un clip target ne soit
  pas jugé uniquement contre des sons source.
- Aucun entraînement : environ 3 minutes de calcul sur un GPU portable de 4 Go.

### Calibration, `calibrate.py`

- **Brut** : score ramené à [0, 1] (min-max), c'est-à-dire ce qu'on ferait naïvement.
- **Platt** : régression logistique sur le score. **Isotonic** : fonction croissante en escalier.
- Validation croisée en 5 plis sur les 200 clips de test : chaque clip est calibré par un
  modèle qui ne l'a pas vu.
- **ECE** : écart moyen entre la probabilité annoncée et la fréquence réelle de panne.
  **Brier** : erreur quadratique moyenne de la probabilité (0,25 = toujours répondre 50 %).

### Métriques de détection (définition officielle DCASE), `eval.py`

- AUC source / AUC target : normaux d'un domaine vs toutes les pannes.
- pAUC : AUC limitée à moins de 10 % de fausses alarmes.
- Score global : moyenne harmonique des trois.

## 5. Résultats

### Détection

| Machine | Modèle | AUC source | AUC target | pAUC | Moy. harmonique |
|---|---|---|---|---|---|
| fan | Baseline officiel DCASE (MSE) ¹ | 0,710 | 0,388 | 0,495 | — |
| fan | Notre autoencodeur | 0,706 | 0,358 | 0,488 | 0,480 |
| fan | AST + kNN | 0,544 | 0,469 | 0,498 | 0,502 |
| valve | Baseline officiel DCASE (MSE) ¹ | 0,635 | 0,672 | 0,574 | — |
| valve | Notre autoencodeur | 0,541 | 0,616 | 0,535 | 0,561 |
| valve | **AST + kNN** | **0,743** | **0,891** | **0,692** | **0,766** |

¹ Moyennes publiées sur la [page officielle de la tâche](https://dcase.community/challenge2025/task-first-shot-unsupervised-anomalous-sound-detection-for-machine-condition-monitoring).
Notre autoencodeur reproduit le baseline sur fan. Sur valve, il est un peu en dessous ;
c'est un seul entraînement (graine 42), alors que le chiffre officiel est une moyenne de
plusieurs entraînements, avec un écart-type publié de 2,9 points sur l'AUC source.

![Distribution des scores sur valve](results/figures/scores_valve.png)

### À quoi servent les 10 clips target ?

On a repris AST + kNN (dernière couche, k = 1) sur les mêmes 200 clips de test par
machine. On cherche le plus proche voisin parmi les 990 sons source, puis on ajoute
les 10 sons normaux target.

| Machine | Références | AUC source | AUC target | pAUC | Moy. harmonique |
|---|---|---|---|---|---|
| fan | 990 | 0,774 | 0,262 | 0,478 | 0,417 |
| fan | 990 + 10 | 0,548 | 0,484 | 0,498 | 0,509 |
| valve | 990 | 0,725 | 0,875 | 0,688 | 0,755 |
| valve | 990 + 10 | 0,725 | 0,886 | 0,688 | 0,757 |

Sur **fan**, le score baisse pour les 100 clips target, pannes comprises. L'AUC
target remonte, mais l'AUC source baisse puisque les deux AUC utilisent les mêmes
pannes. Au total, on reste proche du hasard. Sur **valve**, seuls 5 scores sur 200
changent. Le modèle se débrouillait déjà bien avec les 990 sons source.

Les deux lignes de chaque machine utilisent les mêmes embeddings, recalculés sur CPU
pour cet essai. Les valeurs avec 990 + 10 diffèrent légèrement du premier calcul sur GPU.

### Calibration (ECE, plus bas = mieux)

| Machine | Modèle | Brut | Platt | Isotonic | Brier (Platt) |
|---|---|---|---|---|---|
| fan | Autoencodeur | 0,217 | 0,040 | 0,064 | 0,253 |
| fan | AST + kNN | 0,214 | 0,059 | 0,042 | 0,252 |
| valve | Autoencodeur | 0,154 | **0,010** | 0,095 | 0,247 |
| valve | AST + kNN | 0,161 | 0,040 | 0,091 | **0,174** |

![Diagrammes de fiabilité sur valve](results/figures/reliability_valve.png)

Toutes les valeurs sont dans `results/results.csv`, `results/calibration.csv`,
`results/ast_grid.csv` et `results/target_ablation.csv`.

## 6. Ce qui marche, ce qui ne marche pas

**Ce qui marche**
- Notre pipeline reproduit le baseline officiel sur fan.
- Un modèle pré-entraîné, sans entraînement, bat le baseline sur valve : +0,20 de moyenne
  harmonique, et l'AUC target passe de 0,62 à 0,89. Le changement de conditions y est
  bien mieux géré.
- La calibration de Platt divise l'ECE par 3,5 à 15 avec seulement 200 clips.

**Ce qui ne marche pas**
- **Fan** : aucun modèle ne fait mieux que le hasard dans les nouvelles conditions. Le
  baseline officiel non plus (AUC target 0,39).
- **Calibrer ne crée pas de détection.** Sur fan, les probabilités calibrées sont
  « honnêtes » (ECE 0,04) mais valent environ 50 % pour tous les sons, ce qui les rend
  inutiles (Brier 0,25). La calibration n'est utile que si le modèle sépare déjà normal
  et panne, comme AST sur valve (Brier 0,17).
- Aucun réglage d'AST (couche, k, normalisation) ne gagne de façon cohérente sur les deux
  machines (`results/ast_grid.csv`).

## 7. Limites

- **La calibration utilise des pannes étiquetées**, ici celles du test, en validation
  croisée. En usine, il faudrait quelques pannes connues par machine.
- **2 machines sur 7** et 200 clips de test par machine : les diagrammes de fiabilité sont
  bruités, et un écart de quelques points d'AUC n'est pas significatif.
- **Un seul entraînement** de l'autoencodeur, sans moyenne sur plusieurs graines.
- **Pistes** : les 7 machines, des modèles pré-entraînés spécialisés (BEATs), l'adaptation
  au domaine target, une calibration sans étiquettes (p-value sur des normaux mis de
  côté), et le zéro-shot texte-audio (CLAP).

---

## Lancer le projet

### Installation

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows   (Linux/Mac : source .venv/bin/activate)
pip install -r requirements.txt # pour le GPU : installer d'abord torch depuis pytorch.org
```

Sur Colab / Kaggle, `pip install -r requirements.txt` suffit.

### Tout reproduire (environ 30 min avec un GPU, 1,1 Go de disque)

```bash
python run_all.py                       # fan + valve
```

### Étape par étape

```bash
python download.py --list               # taille de chaque machine
python download.py --machine valve      # zip DCASE (~262 Mo), vérifié par MD5
python train_ae.py --machine valve      # modèle 1 : autoencodeur (≈ 8 min GPU)
python embed_knn.py --machine valve     # modèle 2 : AST + kNN (≈ 3 min GPU, modèle ~330 Mo)
python calibrate.py --machine valve     # probabilité calibrée, ECE, diagramme de fiabilité
python figures.py --machine valve       # figures + results/summary_valve.md
python ablate_target.py --machines valve # avec et sans les 10 clips target
python explore_ast.py                   # 56 réglages AST sur fan + valve
```

### Où vont les fichiers

- **Code et résultats** (versionnés) : ce dépôt.
- **Données** (jamais versionnées) : `DATA_DIR` si la variable est définie, sinon
  `~/advanced_ai_data` si le projet est dans OneDrive (pour éviter la synchronisation),
  sinon `./data`. Le dossier contient `raw/` (zips), `features/` (log-mel et embeddings
  en cache) et `checkpoints/` (poids).

## Structure du code

```
config.py              chemins + hyperparamètres (identiques au baseline DCASE)
download.py            téléchargement Zenodo (reprise si coupure + vérification MD5)
data.py                lecture des .wav dans le zip, log-mel, cache disque
models/autoencoder.py  autoencodeur dense du baseline DCASE (640 -> 8 -> 640)
train_ae.py            modèle 1 : entraînement + scores de l'autoencodeur
embed_knn.py           modèle 2 : embeddings AST + plus proche voisin
ablate_target.py       apport des 10 clips target pour AST + kNN
explore_ast.py         robustesse : 56 réglages AST sur les deux machines
calibrate.py           score -> probabilité (Platt, isotonic), ECE, Brier
eval.py                métriques DCASE (AUC, pAUC, moyenne harmonique), ECE, journal CSV
figures.py             spectrogrammes, histogrammes, tableau récapitulatif
run_all.py             enchaîne tout
results/               résultats versionnés : CSV, figures, scores par clip
```

## Reproductibilité

- Graine fixée (42) pour Python, NumPy, PyTorch et le découpage de la validation croisée.
  Le GPU garde un léger non-déterminisme : ±0,01 d'AUC possible.
- Chaque lancement ajoute une ligne dans `results/results.csv`, avec la date et les réglages.

## Notes Windows

- Python du Microsoft Store : `pip install torch` peut échouer (« Long Path »). Créez le venv
  dans un chemin court, par exemple `C:\Users\<vous>\advanced_ai_data\.venv`.
- `CERTIFICATE_VERIFY_FAILED` (antivirus ou proxy) : `pip install --use-feature=truststore ...`.
  Le code active `truststore` automatiquement pour les téléchargements.

## Sources

- Données et baseline : DCASE 2025 Challenge, Task 2, et
  [baseline officiel](https://github.com/nttcslab/dcase2023_task2_baseline_ae).
- Modèle AST : Gong et al., *AST: Audio Spectrogram Transformer* (Interspeech 2021), poids
  [MIT/ast-finetuned-audioset-10-10-0.4593](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593).

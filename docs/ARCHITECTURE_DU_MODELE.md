# Architecture du modèle d'éveil livré

Ce document décrit de bout en bout le modèle remis le 7 décembre 2026 : ce qu'il lit, comment chacun de ses
cinq membres transforme un essai en probabilité, comment ces probabilités sont combinées, et ce qui répond
quand il ne peut pas tourner. La fiche technique, avec les chiffres et les licences, est
[`model/MODEL_CARD.md`](../model/MODEL_CARD.md) ; le code de prédiction est dans [`model/`](../model/).

![Architecture du modèle livré](../analysis/reproduce/figures/architecture.png)

*Le schéma est dessiné par `python analysis/reproduce/architecture.py`.*

## Ce que le modèle prédit

Pour chaque essai (une vidéo de 10 s vue par une personne), le modèle donne `p_high_arousal`, la probabilité
que la personne ait noté cette vidéo **au-dessus de sa propre médiane d'éveil**. Au-dessus de 0,5, la réponse
est « éveil élevé ». La mesure de performance est l'exactitude équilibrée par participant, et le hasard vaut
0,5.

La cible est relative à chaque personne, parce que deux personnes n'utilisent pas l'échelle de 1 à 9 de la
même façon. Le modèle ne lit **jamais** les notes de la personne qu'il prédit.

## 1 · Les entrées d'un essai

Deux sortes d'entrées, toutes deux tirées des enregistrements de la séance :

| Entrée | Contenu | Code |
|---|---|---|
| **Fenêtre de l'essai** | de 5 s avant le début de la vidéo jusqu'à sa fin (15 s) : la puissance EEG par bande (une valeur par seconde), l'ECG, la respiration et la conductance de la peau (EDA) | `analysis/inputs.py` (`trial_windows`), `model/fusion.py` |
| **Mesures par essai** | 19 mesures : changements de la peau, du cœur et de la respiration pendant la vidéo, exposant et décalage 1/f de l'EEG, oscillations thêta, alpha et bêta par région, plus la place de l'essai dans la séance | `extraction/extra.py`, `model/combined.py` (`place`) |

Toutes les entrées sont centrées dans la personne ou dans la séance, à partir de l'enregistrement seul.
Le modèle n'utilise ni la vidéo, ni les données des yeux : les organisateurs ont annoncé que le regard et la
pupille ne sont pas alignés avec les autres signaux.

## 2 · Les cinq membres

Chaque membre donne sa propre probabilité d'éveil élevé. Trois membres apprennent une représentation des
signaux, et deux lisent les mesures par essai.

### `fusion` : l'alignement entre signaux

1. **Les encodeurs.** Quatre petits réseaux convolutifs à trois couches, un par signal (EEG, cœur,
   respiration, peau). Chacun transforme une fenêtre en un vecteur de 32 dimensions, de norme 1.
2. **L'entraînement, sans aucune note.** Sur 518 séances, dont celles des participants d'exploration,
   l'apprentissage contrastif rapproche les vecteurs des quatre signaux d'une même fenêtre et écarte ceux des
   autres fenêtres. Les encodeurs apprennent ainsi ce que le cerveau et le corps ont en commun à un moment
   donné.
3. **Le résumé pic-fin.** Le corps répond avec quelques secondes de retard. Chaque essai est donc encodé sur
   sa fenêtre et sur des fenêtres décalées de +2 et +4 s. Le résumé est la moyenne du maximum de ces
   vecteurs et du vecteur décalé de +4 s.
4. **La régression.** Les 4 × 32 dimensions sont centrées-réduites dans chaque personne, puis passent dans
   une régression logistique à deux classes, où chaque essai d'entraînement pèse selon l'écart de sa note
   à la médiane de la personne. Sa régularisation C est choisie par une validation croisée interne sur des
   personnes entières (0,3 pour un exemplaire, 0,1 pour les quatre autres).
5. **Cinq exemplaires**, entraînés avec des graines différentes ; leur moyenne fait la probabilité du
   membre.

### `body` : le corps lu par des encodeurs pré-entraînés

La même construction que `fusion`, mais le cœur est lu par **HuBERT-ECG** (Coppola et al. 2024), et la
respiration et la peau par **Mantis** (Feofanov et al. 2025). Ces deux modèles, pré-entraînés sur de grandes
bases de signaux, restent figés ; leurs poids sont téléchargés depuis Hugging Face au moment de la
prédiction. C'est le membre le plus utile : le retirer fait perdre environ 0,006 sur les deux séries de
graines.

### `jepa` : la prédiction entre signaux

1. **Les encodeurs** sont entraînés par prédiction dans l'espace des représentations (JEPA) : le vecteur
   d'un signal est prédit à partir de la moyenne des vecteurs des autres, et la cible est une copie lissée
   de l'encodeur (moyenne mobile exponentielle). Il n'y a pas d'exemples négatifs, et aucune note.
2. **Le décalage.** Le cœur, la respiration et la peau sont lus **6 s après** l'EEG, à l'entraînement comme
   à la prédiction, pour suivre la réponse lente du corps (`analysis/inputs.py`, `lagged_windows`).
3. **La régression**, pondérée de la même façon, sur cinq exemplaires.

Ce membre a été livré par décision de l'auteur, sans remplir la règle du projet (voir plus bas).

### `logistic` et `boosting` : les mesures par essai

Les 19 mesures et la place dans la séance passent dans une **régression logistique** (`logistic`) et dans
des **arbres de décision boostés** (`boosting`), les deux avec la même pondération des essais. Les deux
membres lisent les mêmes mesures, ce qui les rend en partie redondants.

## 3 · La combinaison

1. **La moyenne** des cinq probabilités.
2. **Le lissage entre voisins.** Les notes de deux essais consécutifs sont un peu corrélées (0,118) : chaque
   probabilité devient 0,9 × la sienne + 0,1 × la moyenne de l'essai précédent et du suivant, s'ils sont à
   moins de 120 s.
3. **Le recentrage.** Chaque probabilité est d'abord centrée sur la médiane de la personne, puis déplacée
   vers la médiane de sa séance, ce déplacement étant réduit pour les petites séances, d'un facteur
   n / (n + 32) pour une séance de n essais :
   `p − (médiane de la personne − 0,5) − n / (n + 32) × (médiane de la séance − médiane de la personne)`.
   Comme la cible est la médiane de chaque personne, environ la moitié de ses essais doivent être « élevés ».

Le résultat est `p_high_arousal`, écrit dans `predictions.csv`.

## 4 · Les replis

Pour que chaque essai reçoive une réponse, `model/predict.py` descend une chaîne de replis et note dans la
colonne `model` celui qui a répondu :

1. **`combined`**, le modèle décrit ci-dessus ;
2. si torch manque, si les poids pré-entraînés ne peuvent pas être téléchargés ou si la séance est illisible
   pour lui : **`fusion_measures`** ou **`fusion`**, l'ancien modèle multimodal (`model/fusion_model.npz`) ;
3. **`heart_eda`**, un modèle à deux signaux, le cœur et la peau (`model/arousal_model.json`) ;
4. **`none`** : 0,5 quand l'essai n'a aucun signal.

## Entraînement

- **Les données** : les 240 participants de confirmation ayant des essais utilisables (14 849 essais notés).
  Le découpage entre participants d'exploration et de confirmation a été figé le 11 novembre 2026, avant
  tout résultat.
- **Qui voit les notes** : les encodeurs apprennent sans aucune note ; seules les régressions, les arbres et
  le choix de C les voient.
- **La pondération** : chaque essai d'entraînement pèse |note − médiane des notes de la personne|, ramené à
  une moyenne de 1. Un essai noté à la médiane, ambigu, ne pèse rien.
- **Les commandes**, dans l'ordre : section « Run and reproduce » de `model/MODEL_CARD.md`.

## Performance

Mesurée sur des personnes jamais vues à l'entraînement : les participants sont répartis en groupes, et
chaque groupe est prédit par des modèles entraînés sur les autres.

| | Exactitude équilibrée |
|---|---|
| Hasard | 0,500 |
| **Modèle livré** (graines 1 à 5 / 6 à 10) | **0,571 / 0,569** |
| Connaître la vidéo (référence, jamais une entrée) | 0,697 |
| Plafond d'un prédicteur parfait de la partie fiable d'une note | environ 0,75 |

Le modèle lit surtout **la part du clip**, ce que la vidéo fait ressentir à tout le monde (corrélation 0,26),
et très peu la part propre à la personne (0,06). Le détail est dans le notebook
[4 · What the model reads](../notebooks/04_what_the_model_reads.ipynb).

## Comment l'architecture a été choisie

Chaque changement a été testé avec une règle écrite avant le calcul : le gain devait être positif, avec un
intervalle excluant zéro, sur les graines 1 à 5 **et** sur cinq nouvelles graines 6 à 10. Sur 53 changements
testés, trois ont rempli la règle : l'alignement sur plus d'enregistrements, la moyenne de cinq graines, et
le modèle combiné. Les autres éléments de l'architecture (pondération des essais, place dans la séance,
lissage, recentrage réduit, résumé pic-fin, membre `jepa`, décalage de 6 s, choix de C) ont été livrés par
décision de l'auteur, sans avoir montré de gain : leurs intervalles contiennent zéro. Ils sont listés avec
leurs écarts dans `model/MODEL_CARD.md`, et tous les tests dans la section 8 de
[`docs/RESULTATS.md`](RESULTATS.md).

## Où se trouve chaque partie dans le code

| Partie | Fichier |
|---|---|
| Point d'entrée de la plateforme | `process.py` → `model/predict.py` |
| Fenêtres, décalage | `analysis/inputs.py` |
| Encodeurs de la fusion (prédiction en numpy, sans torch) | `model/fusion.py` |
| Encodeurs pré-entraînés du corps | `model/body.py`, `model/third_party/mantis` |
| Combinaison, lissage, recentrage | `model/combined.py` |
| Entraînement et décisions successives | `model/train_combined.py`, `model/reweight_combined.py` |
| Fichiers du modèle | `model/combined_model.npz`, `model/combined_boosting.pkl` |

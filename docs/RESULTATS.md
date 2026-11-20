# Résultats chiffrés (au 19 novembre 2026)

Ce document rassemble les chiffres importants des fichiers de résultats de `out/confirmation/` et de
`out/faced/`, qui restent hors du dépôt. Il ne contient que des valeurs agrégées : aucune valeur d'un
participant, d'une session ou d'un essai isolé.

**C'est un document d'analyse : il n'est pas destiné à être commité.**

Lecture :
- **Confirmatoire** : H1 à H3, testées une seule fois le 11/11, code figé au commit `faa3815`.
- **Exploratoire** : tout le reste, lancé après. Chaque script a écrit sa règle de décision avant de
  regarder le résultat, mais ces analyses restent exploratoires.
- Les intervalles sont des intervalles de confiance à 95 %. « IC » = intervalle de confiance.
- Sauf mention contraire, un coefficient β de l'exposant est la variation de l'exposant EEG pour un point
  de note, à l'intérieur de chaque personne.

## 1. Les données utilisées

| | Valeur |
|---|---|
| Participants de confirmation | 253 (63 autres en exploration) |
| Sessions de confirmation extraites | 418 sur 425 (7 exclues : enregistrées à 998 ou 999 Hz) |
| Sessions nettoyées de l'artefact cardiaque | 50 (30 participants) |
| Essais exclus par les règles cardiaques | 1 307 essais, 20 sessions |
| Variance de la note d'arousal | 8,7 % entre personnes, 31,6 % due à la vidéo, 59,7 % résiduelle |
| Variance de la note de valence | 1,7 % entre personnes, 72,8 % due à la vidéo, 25,4 % résiduelle |
| Vidéos | 252 dans l'ensemble de confirmation |

## 2. Résultats confirmatoires (H1 à H3)

| Hypothèse | Estimation | IC 95 % | p | Essais / personnes | Décision |
|---|---|---|---|---|---|
| **H1** : l'exposant suit l'arousal noté, dans chaque personne | β = +0,0049 | [+0,0014 ; +0,0084] | 0,007 | 15 333 / 241 | **Confirmée** |
| H1, effet de la valence (même modèle) | β = −0,0041 | [−0,0078 ; −0,0005] | 0,027 | 15 333 / 241 | — |
| **H1b** : plus avec l'arousal qu'avec la valence | différence = +0,0008 | [−0,0044 ; +0,0059] | — | 15 333 / 241 | **Non confirmée** |
| **H2a** : H1 sur les sessions nettoyées, avant nettoyage | β = +0,0141 | [+0,0053 ; +0,0230] | 0,002 | 1 831 / 30 | — |
| **H2a** : H1 sur les sessions nettoyées, après nettoyage | β = +0,0134 | [+0,0065 ; +0,0202] | 0,0001 | 1 831 / 30 | — |
| **H2b** : H1 avec la fuite cardiaque et la fréquence cardiaque en covariables | β = +0,0061 | [+0,0025 ; +0,0098] | 0,001 | 14 011 / 229 | — |
| **H2** (les deux contrôles) | | | | | **Confirmée** |
| H2c : 20 électrodes les moins contaminées | non faisable | | | | les tables ne gardent que des moyennes par région |
| **H3** : l'exposant et la réponse cardiaque covarient | β = +0,0050 par bpm | [+0,0029 ; +0,0071] | 3 × 10⁻⁶ | 19 160 / 242 | — |
| H3, témoin « même vidéo, autre personne » (200 permutations) | β = +0,0044 | | 0,005 | 19 160 / 242 | — |
| **H3** (les deux conditions) | | | | | **Confirmée** |

Facteurs de Bayes (BF01, plus petit = plus en faveur de l'effet) :
- H1 : BF01 = 3,2, donc un peu en faveur de l'absence d'effet, malgré p = 0,007 ;
- H2a après nettoyage : 0,03 ;
- H3 : 0,004.

Taille de l'effet H1 : +0,0107 unité d'exposant par écart type de l'arousal centré par personne,
IC [+0,0030 ; +0,0184]. C'est un petit effet.

Puissance et erreurs de type S et M (Gelman et Carlin, `analysis/multiplicity.py`) :

| | Effet vrai supposé | Puissance | Exagération attendue |
|---|---|---|---|
| H1 | égal à l'estimation | 0,78 | ×1,14 |
| H1 | moitié de l'estimation | 0,27 | ×1,89 |
| H1 | quart de l'estimation | 0,10 | ×3,57 |
| H3 | égal à l'estimation | 0,997 | ×1,00 |
| H3 | moitié de l'estimation | 0,65 | ×1,24 |

## 3. Réplication de H1 sur FACED (exploratoire)

FACED : Chen et al. 2023, *Scientific Data* 10, 740, doi:10.1038/s41597-023-02650-w ; Synapse syn50614194 ;
copie BIDS NEMAR nm000112 (CC-BY-4.0). Modèle lancé une seule fois le 12/11, même mesure et même modèle
que H1.

| | Estimation | IC 95 % | p |
|---|---|---|---|
| FACED, arousal (123 personnes, 3 444 essais) | β = −0,0004 | [−0,0053 ; +0,0046] | 0,88 |
| FACED, arousal, standardisé | −0,0007 | [−0,0095 ; +0,0082] | |
| HABS, arousal, standardisé | +0,0107 | [+0,0030 ; +0,0184] | |
| FACED, valence | β = −0,0052 | [−0,0095 ; −0,0009] | 0,018 |
| HABS et FACED combinés | +0,0058 | [−0,00002 ; +0,0116] | 0,051 |
| Différence HABS − FACED | z = −1,89 | | 0,058 |

**Décision écrite avant : « incohérent ».** H1 ne se retrouve pas dans FACED. L'effet de la valence, lui,
a le même signe dans les deux jeux. Aucune région de FACED ne montre d'effet de l'arousal (frontale,
centrale, postérieure, premières 10 s : tous les IC contiennent 0).

## 4. Robustesse de H1 et H3 (exploratoire)

| Question | H1 (β de l'arousal) | H3 (β de la fréquence cardiaque) |
|---|---|---|
| Sans contrôle (rappel) | +0,0049 [+0,0014 ; +0,0084] | +0,0050 [+0,0029 ; +0,0071] |
| Avec la respiration en covariable | +0,0054 [+0,0019 ; +0,0090] | +0,0046 [+0,0025 ; +0,0068] |
| Avec les oscillations (thêta, alpha, bêta) | +0,0048 [+0,0014 ; +0,0082] | +0,0054 [+0,0034 ; +0,0075] |
| Avec les clignements et saccades | +0,0050 [+0,0015 ; +0,0086] | +0,0049 [+0,0028 ; +0,0070] |
| Avec la méthode FOOOF au lieu de la régression figée | +0,0049 [+0,0016 ; +0,0083] | |
| Exposant avant la vidéo (le lien ne peut pas y être une réaction) | −0,0012 [−0,0041 ; +0,0018] | |
| Exposant pendant moins avant la vidéo | +0,0057 [+0,0020 ; +0,0094] | |
| Exposant pendant, ajusté sur celui d'avant | +0,0052 [+0,0019 ; +0,0085] | |
| Placebo : note de l'essai précédent | −0,0025 [−0,0055 ; +0,0006] | |
| Placebo : note de l'essai suivant | +0,0008 [−0,0023 ; +0,0039] | |
| Note de l'essai, avec les deux voisines | +0,0059 [+0,0020 ; +0,0098] | |
| Arousal au carré (notes extrêmes) | +0,0006 [−0,0006 ; +0,0017] | |
| Pente pour les vidéos déplaisantes en plus | +0,0009 [−0,0050 ; +0,0069] | |
| Hétérogénéité entre les 5 cohortes | p = 0,35 | p = 0,37 |
| Interaction avec le jour d'enregistrement | −0,0010 [−0,0059 ; +0,0040] | +0,0004 [−0,0023 ; +0,0032] |
| Sessions nettoyées, avant / après | | +0,0042 [−0,0024 ; +0,0107] / +0,0034 [−0,0031 ; +0,0098] (2 440 essais) |
| Interaction avec la fuite cardiaque | | −0,0005 [−0,0024 ; +0,0013] |
| H3 extrapolé à une fuite nulle | | +0,0057 [+0,0025 ; +0,0088] |
| Sessions à fuite faible / forte | | +0,0060 [+0,0034 ; +0,0085] / +0,0061 [+0,0031 ; +0,0091] |
| Lien au niveau des vidéos (une moyenne par vidéo) | | −0,0002 [−0,0090 ; +0,0087] |

À retenir :
- H1 tient avec tous les contrôles. Il n'existe pas avant la vidéo, et ne suit pas la note des essais
  voisins.
- H3 ne dépend pas de la fuite cardiaque, mais n'existe pas au niveau des vidéos. Sur les sessions
  nettoyées, il y a trop peu d'essais pour conclure.

Par région, H1 donne : frontale +0,0058 [+0,0018 ; +0,0097], centrale +0,0045 [+0,0009 ; +0,0081],
postérieure +0,0047 [+0,0012 ; +0,0082].

## 5. L'exposant au-delà des signaux du corps (exploratoire)

Coefficients en points de note par écart type du signal (centré par personne), effet fixe vidéo.

| Signal | Arousal, seul | Arousal, avec tous les signaux | Valence, seul |
|---|---|---|---|
| **Exposant EEG** | +0,052 [+0,023 ; +0,081] | **+0,087 [+0,052 ; +0,122]** | −0,026 [−0,048 ; −0,005] |
| Pupille | −0,007 [−0,035 ; +0,022] | −0,006 [−0,040 ; +0,028] | +0,005 [−0,016 ; +0,026] |
| Conductance de la peau | +0,036 [+0,004 ; +0,068] | +0,029 [−0,006 ; +0,064] | −0,037 [−0,061 ; −0,012] |
| Fréquence cardiaque | −0,013 [−0,043 ; +0,018] | −0,017 [−0,053 ; +0,018] | +0,020 [−0,003 ; +0,043] |
| Fréquence respiratoire | +0,019 [−0,010 ; +0,048] | +0,025 [−0,009 ; +0,059] | +0,024 [+0,003 ; +0,046] |
| Amplitude respiratoire | +0,007 [−0,023 ; +0,036] | −0,020 [−0,054 ; +0,015] | +0,019 [−0,003 ; +0,041] |

Le gain de l'exposant au-delà du corps (10 429 essais) résiste à la correction de Holm sur tous les tests
(p = 10⁻⁶). Gain par région : frontale +0,099, centrale +0,078, postérieure +0,077.

**Au niveau des vidéos** (une moyenne par vidéo), ce sont la conductance (+0,066 [+0,043 ; +0,088]) et la
fréquence respiratoire (+0,051 [+0,033 ; +0,068]) qui suivent l'arousal, pas l'exposant (−0,010
[−0,029 ; +0,009]).

La respiration ne suit pas l'arousal à l'intérieur des personnes (fréquence +0,026 [−0,012 ; +0,064]).

## 6. Couplage cerveau-cœur (exploratoire)

| Analyse | Résultat |
|---|---|
| Le cerveau prédit le cœur (R² hors échantillon, 14 004 essais, 229 personnes) | R² = 0,050 ; témoin entre vidéos p = 0,01 |
| Le cœur prédit le cerveau | R² = 0,003 ; témoin p = 0,01 |
| Sens cerveau → cœur moins cœur → cerveau | +0,047 [+0,036 ; +0,059] |
| Le couplage cerveau → cœur change-t-il avec l'arousal ? | R² plus haut de +0,021 [+0,004 ; +0,039] pour les essais d'arousal élevé |
| Les mêmes, sans le muscle (EMG retiré des deux côtés) | R² = 0,008 et 0,013 ; sens : −0,005 [−0,011 ; +0,001] ; arousal : IC contient 0 |
| Alignement contrastif cerveau-cœur (414 sessions, AUC de retrouver la bonne fenêtre) | brut 0,615 ; nettoyé 0,616 ; autre personne 0,503 |
| Le même, avec respiration seule | 0,908 |
| Le même, après retrait du muscle et de la respiration | 0,535 [0,531 ; 0,540] : un couplage reste |
| Potentiel évoqué cardiaque contre l'arousal (20 625 essais, 251 personnes) | −0,041 [−0,108 ; +0,027] : aucun effet, ni dans les témoins, ni par région |
| Modèle SDG de Candia-Rivera (40 tests par famille, 20 878 essais, 251 personnes) | aucun test ne résiste à Holm, même dans sa famille |
| Exposants 1/f du cerveau et du cœur, entre personnes (241 personnes) | β = −0,157 [−0,266 ; −0,037], r = −0,15 |
| Les mêmes, d'un jour à l'autre | +0,050 [−0,108 ; +0,226] |
| Les mêmes, par blocs de 3 min, et leur lien avec l'arousal | interaction +0,010 [−0,030 ; +0,051] |

À retenir :
- Le cerveau prédit un peu le cœur, au-delà de la vidéo, mais l'essentiel passe par le muscle.
- Le HEP et le modèle SDG ne montrent rien.

## 7. Prédire l'arousal noté de personnes jamais vues (exploratoire)

Exactitude équilibrée (0,5 = hasard), régression logistique, plis faits de personnes et de vidéos
entières, nul par permutation.

| Signaux | Exactitude équilibrée | AUC |
|---|---|---|
| Cœur et peau | 0,527 [0,516 ; 0,536] | 0,536 |
| Tout le corps | 0,524 [0,515 ; 0,534] | 0,534 |
| Yeux | 0,508 [0,499 ; 0,516] | 0,509 |
| Exposant et offset | 0,506 [0,497 ; 0,515] | 0,508 |
| Puissance par bande | 0,519 [0,511 ; 0,527] | 0,524 |
| Tout l'EEG | 0,519 [0,510 ; 0,529] | 0,523 |
| Tous les signaux | 0,535 [0,525 ; 0,545] | 0,548 |
| **Connaître la vidéo seulement** | **0,697 [0,683 ; 0,710]** | **0,770** |

- Un protocole négligent (plis mêlant les personnes, sans grouper) gonfle l'EEG de 0,519 à 0,543, et
  « tous les signaux » de 0,535 à 0,544.
- Aucun test de prédiction ne résiste à la correction de Holm.

## 8. Le modèle multimodal et le modèle livré (exploratoire)

Exactitude équilibrée sur les mêmes 10 247 essais (215 personnes), plis de personnes entières.

| Modèle | Exactitude équilibrée | AUC |
|---|---|---|
| Deux signaux (cœur et peau), le repli | 0,526 [0,516 ; 0,536] | 0,536 |
| 24 mesures par essai | 0,539 [0,530 ; 0,549] | 0,549 |
| Cerveau seul (encodeur appris) | 0,518 [0,509 ; 0,527] | 0,522 |
| Corps seul (encodeurs appris) | 0,534 [0,524 ; 0,544] | 0,549 |
| Multimodal (cerveau, cœur, respiration, peau) | 0,536 [0,526 ; 0,546] | 0,553 |
| Multimodal, alignement sur plus d'enregistrements | 0,548 [0,539 ; 0,558] | 0,566 |
| Le même, moyenne de cinq graines (base des variantes) | 0,554 | |
| Moyenne avec la régression sur les mesures | 0,559 [0,549 ; 0,569] | |

Changements testés un à un (écart avec la référence, IC 95 %) :

| Changement | Écart | Livré ? |
|---|---|---|
| Alignement sur plus d'enregistrements (les nôtres et l'exploration) | +0,012 [+0,001 ; +0,023] | oui, le 13/11 |
| Le même, vérifié sur cinq nouvelles graines | de +0,005 à +0,016 selon la graine | règle remplie |
| Moyenne de cinq graines | +0,009 [+0,004 ; +0,014] | oui, le 13/11 |
| Encodeurs entraînés avec les notes | −0,000 [−0,011 ; +0,010] | non |
| Puissance par électrode | +0,000 [−0,011 ; +0,012] | non |
| Jeu externe BBBD en plus | −0,009 [−0,019 ; +0,001] (contre l'alignement retenu) | non |
| Seuil propre à chaque personne | +0,004 [−0,001 ; +0,008] | non |
| Alignement trois fois plus long | −0,004 [−0,012 ; +0,005] | non |
| Alignement entre personnes sur la même vidéo | −0,006 [−0,013 ; +0,001] | non |
| Régression sur l'ordre des notes | +0,004 [−0,002 ; +0,010] | oui le 14/11, par décision de l'équipe |
| Moyenne avec la régression sur les mesures | +0,005 [−0,002 ; +0,013] | oui le 14/11, par décision de l'équipe |
| Objectif propre à chaque modalité | +0,000 [−0,009 ; +0,010] | non |
| Modalité abandonnée au hasard | −0,008 [−0,016 ; +0,001] | non |
| Corps lu 2 s après le cerveau | −0,003 [−0,012 ; +0,006] | non |
| Cœur par HuBERT-ECG, figé | −0,000 [−0,009 ; +0,009] | non |
| Cœur par HuBERT-ECG, deux couches réentraînées | −0,003 [−0,012 ; +0,007] | non |
| Cœur, respiration, peau pré-entraînés (HuBERT-ECG, Mantis), figés | +0,011 [−0,000 ; +0,022] | non (l'IC touche 0) |
| Respiration et peau par Mantis, notre cœur | +0,001 [−0,008 ; +0,011] | non |
| Les trois pré-entraînés, deux couches réentraînées | +0,006 [−0,005 ; +0,016] | non |
| Les trois pré-entraînés, adaptateurs LoRA (rang 4) sur les deux mêmes couches | +0,009 [−0,001 ; +0,020] | non |
| Fenêtres qui se recouvrent retirées des négatifs, choisi dans une boucle interne (gardé dans 11 groupes sur 25) | −0,001 [−0,007 ; +0,005] ; partout, pour information : −0,002 [−0,009 ; +0,005] | non |

Trois changements de l'entraînement, jugés contre la référence réentraînée sur la carte graphique (0,551),
choisis pour chaque groupe dans une boucle interne sur les seuls participants d'entraînement :

| Changement | Gardé dans | Écart (score honnête) | Partout, pour information |
|---|---|---|---|
| Montée puis cosinus du pas, décroissance des poids de 0,05 | 11 groupes sur 25 | −0,002 [−0,008 ; +0,005] | −0,003 [−0,011 ; +0,006] |
| Négatifs pris dans toutes les sessions du lot, sauf même vidéo | 11 groupes sur 25 | +0,005 [−0,001 ; +0,010] | −0,003 [−0,010 ; +0,005] |
| Perte sigmoïde (SigLIP) à la place de la perte softmax | 10 groupes sur 25 | −0,002 [−0,008 ; +0,004] | −0,005 [−0,014 ; +0,004] |

Aucun ne remplit la règle ; le modèle livré reste inchangé.

Le 19/11, même boucle interne et même référence : **plus de personnes dans l'alignement**, l'EEG et l'ECG
des 65 personnes de Pavlov et al. 2022 (Scientific Data, doi:10.1038/s41597-022-01414-2 ; OpenNeuro
ds003838, CC0 ; 128 enregistrements sur 130). Gardé dans 9 groupes sur 25 : +0,002 [−0,003 ; +0,008] ;
partout, pour information : −0,002 [−0,010 ; +0,006]. Non livré.

Le 19/11 aussi, deux essais sans réentraînement :
- **probabilités recentrées sur la médiane de chaque séance** (au lieu de chaque personne) : +0,004
  [−0,001 ; +0,009] contre le seuil fixe ; non livré ;
- **moyenne de quatre modèles de nature différente** (`analysis/stack.py` : l'alignement, la régression
  logistique et les arbres boostés sur les mesures, l'alignement au corps pré-entraîné), contre la
  moyenne livrée (alignement + régression) : +0,008 [+0,001 ; +0,015] sur les graines 1 à 5, mais
  +0,006 [−0,001 ; +0,013] sur les graines 6 à 10. La règle demandait les deux : non livré. Pris seul,
  l'alignement au corps pré-entraîné fait 0,565 et 0,560, contre 0,551 et 0,551.

**La vidéo comme repère, pas comme entrée** (décision du 19/11). La note moyenne de la vidéo chez les
participants d'entraînement fait 0,697 sur des vidéos déjà vues ; avec tous les signaux en plus, 0,696.
Les signaux n'ajoutent rien à ce que la vidéo dit déjà ; le modèle ne reçoit pas la vidéo.

**Le candidat combiné** (19/11, seizième test, règle écrite avant dans `analysis/stack.py`) réunit
l'alignement au corps pré-entraîné ET aux négatifs entre sessions, la moyenne des quatre modèles, puis le
recentrage par séance. Contre la moyenne livrée : +0,008 [+0,001 ; +0,016] sur les graines 1 à 5
(0,561 contre 0,553) et +0,010 [+0,003 ; +0,018] sur les graines 6 à 10 (0,562 contre 0,552).
**La règle est remplie sur les deux séries.** Le recentrage par séance n'y ajoute rien (moyenne seule :
0,562 et 0,563) ; le gain vient du nouveau membre (0,559 et 0,564 seul).
Le modèle combiné est donc livré (20/11) : `deliver/combined.py`, entraîné par
`deliver/train_combined.py` sur tous les participants d'entraînement. Les poids de HuBERT-ECG et de
Mantis sont téléchargés au lancement ; sans eux, la chaîne livrée avant répond. Performance attendue :
0,561 (validation croisée, graines 1 à 5) ; aucune répétition générale sur des participants mis de côté.

**Combiner autrement les quatre modèles** (20/11, dix-septième et dix-huitième tests, règles écrites
avant dans `analysis/stack.py`, référence : le modèle combiné). Poids choisis dans une boucle interne :
−0,004 [−0,011 ; +0,003] sur les graines 1 à 5 et −0,001 [−0,008 ; +0,006] sur 6 à 10. Moyenne des
logits : −0,001 [−0,002 ; −0,000] et +0,000 [−0,001 ; +0,001]. **Aucune règle n'est remplie** ; la
moyenne simple reste livrée. Explication probable : avec des modèles faibles et corrélés, les poids
estimés ajoutent du bruit (`docs/ETAT_DE_L_ART.md`, partie 15).

**Ordre des notes dans le modèle combiné** (20/11, dix-neuvième test, règle écrite avant dans
`analysis/stack.py`, référence : le modèle combiné). Les régressions de la fusion, du corps et des mesures
apprennent l'ordre des notes au lieu de deux classes : −0,001 [−0,006 ; +0,004] sur les graines 1 à 5 et
+0,001 [−0,004 ; +0,007] sur 6 à 10. **La règle n'est pas remplie** ; le modèle livré ne change pas.
Le membre du corps a dû être relancé sur la carte graphique pour garder ses représentations ; avec les
mêmes graines, le calcul n'est pas reproduit à l'identique (écart jusqu'à 0,3 sur un essai) et le modèle
combiné fait 0,565 au lieu de 0,561. Le hasard de l'entraînement bouge donc le score d'environ 0,4 point,
plus que les écarts testés ce jour.

**Dix graines au lieu de cinq** (20/11, vingtième test, règle écrite avant dans `analysis/stack.py`,
référence : le modèle combiné à cinq graines). Les membres fusion et corps sont moyennés sur dix
entraînements : +0,000 [−0,004 ; +0,005] (graines 1 à 5 et 11 à 15) et −0,001 [−0,006 ; +0,003]
(6 à 10 et 16 à 20). **La règle n'est pas remplie** ; cinq graines lissent déjà le bruit de
l'entraînement. Quatre tests ce jour, aucun gain : proposition d'arrêter les variantes du modèle.

**Référence réentraînée sur la carte graphique.** La référence ci-dessus a été entraînée sur le
processeur, les variantes récentes sur la carte graphique. Contre une référence réentraînée sur la carte
graphique (0,551), deux variantes passent la règle : le corps pré-entraîné figé, +0,013 [+0,003 ; +0,025],
et avec LoRA, +0,012 [+0,002 ; +0,023]. La référence ayant été changée après coup, le corps pré-entraîné
figé a été vérifié sur cinq nouvelles graines (6 à 10, référence et variante sur la carte graphique, règle
écrite avant) : +0,009 [−0,002 ; +0,020]. **Le gain n'est pas confirmé** ; le modèle livré reste inchangé.

**Test sur les participants d'exploration** (une seule fois, le 14/11) :
- modèle livré au 13/11 : 0,543 [0,521 ; 0,566] ;
- avec l'ordre des notes : 0,546 [0,526 ; 0,569] ;
- avec la moyenne sur les mesures : 0,551 [0,531 ; 0,573] ;
- les trois changements réunis : 0,538 [0,517 ; 0,560], écart −0,005 [−0,022 ; +0,012].

Sources des encodeurs externes :
- HuBERT-ECG : Coppola et al. 2024, medRxiv, doi:10.1101/2024.11.14.24317328 ; poids `Edoardo-BS/hubert-ecg-base` (CC BY-NC 4.0) ;
- Mantis : Feofanov et al. 2025, arXiv:2502.15637 ; poids `paris-noah/Mantis-8M` (Apache-2.0) ;
- BBBD : Madsen, Kuppa, Parra 2025, bioRxiv, doi:10.1101/2025.04.29.651259 ; Zenodo doi:10.5281/zenodo.19241964 (CC-BY-4.0).

## 9. Combien de tests, et lesquels résistent

| | Tests | p < 0,05 | Holm dans la famille | Holm sur tous |
|---|---|---|---|---|
| Confirmatoires | 10 | 8 | (sans correction, prévu ainsi) | |
| Exploratoires (43 familles) | 371 | 174 | 82 | 26 |

Les 26 tests qui résistent à Holm sur tous les tests exploratoires portent sur trois choses :
1. H3 et ses contrôles (respiration, oscillations, yeux, fuite cardiaque, jour) ;
2. le gain de l'exposant au-delà des signaux du corps pour l'arousal, au total et par région ;
3. la conductance et la fréquence respiratoire au niveau des vidéos.

Aucun contrôle de H1 ne résiste à Holm sur tous les tests, mais la plupart résistent dans leur famille.
Les variantes du modèle multimodal (section 8) ne sont pas dans ce compte.

## 10. En une phrase par résultat

- **H1** : l'exposant EEG monte un peu avec l'arousal noté, dans chaque personne. L'effet est petit, tient
  avec les contrôles, mais ne se retrouve pas dans FACED.
- **H1b** : il n'est pas plus fort que l'effet de la valence.
- **H2** : il survit au contrôle de l'artefact cardiaque.
- **H3** : l'exposant et la fréquence cardiaque covarient au-delà de la vidéo. C'est le résultat le plus
  solide, mais il n'existe pas au niveau des vidéos. La prédiction d'un organe par l'autre (section 6), elle,
  passe surtout par le muscle.
- **Prédiction** : l'arousal noté de personnes jamais vues se prédit à peine (0,53 à 0,56 d'exactitude
  équilibrée), loin de ce que donne l'identité de la vidéo (0,70).

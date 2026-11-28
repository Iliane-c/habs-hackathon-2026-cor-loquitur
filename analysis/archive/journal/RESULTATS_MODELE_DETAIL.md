# Le modèle multimodal : le journal complet des 44 tests (13 au 25 novembre 2026)

Section 8 de `docs/RESULTS.md` avant son résumé du 25 novembre 2026, sans aucun changement. Le résumé
est resté dans `docs/RESULTS.md` ; le code de ces tests est dans `analysis/archive/analysis/stack_variants.py`.
Les résultats écrits avant le 25 novembre qui lisaient la pupille ou le regard sont à lire avec la réserve
de `docs/RESULTS.md` (les organisateurs ont demandé de ne plus utiliser ces données).

## 8. Le modèle multimodal et le modèle livré (exploratoire)

Exactitude équilibrée sur les mêmes 10 247 essais (215 personnes), plis de personnes entières.

| Modèle | Exactitude équilibrée | AUC | Interprétation |
|---|---|---| --- |
| Deux signaux (cœur et peau), le repli | 0,526 [0,516 ; 0,536] | 0,536 | Le modèle de secours, quand les autres capteurs manquent |
| 24 mesures par essai | 0,539 [0,530 ; 0,549] | 0,549 | Des mesures simples font aussi bien que les encodeurs appris |
| Cerveau seul (encodeur appris) | 0,518 [0,509 ; 0,527] | 0,522 | Le cerveau seul, même avec un encodeur appris, prédit presque rien |
| Corps seul (encodeurs appris) | 0,534 [0,524 ; 0,544] | 0,549 | Le corps porte l'essentiel de ce qui est prévisible |
| Multimodal (cerveau, cœur, respiration, peau) | 0,536 [0,526 ; 0,546] | 0,553 | Combiner les modalités n'aide presque pas |
| Multimodal, alignement sur plus d'enregistrements | 0,548 [0,539 ; 0,558] | 0,566 | Un pré-entraînement plus large aide un peu |
| Le même, moyenne de cinq graines (base des variantes) | 0,554 | | Référence de comparaison des variantes |
| Moyenne avec la régression sur les mesures | 0,559 [0,549 ; 0,569] | | Le meilleur score atteint, encore loin de la vidéo seule (0,697) |

Changements testés un à un (écart avec la référence, IC 95 %) :

| Changement | Écart | Livré ? | Interprétation |
|---|---|---| --- |
| Alignement sur plus d'enregistrements (les nôtres et l'exploration) | +0,012 [+0,001 ; +0,023] | oui, le 13/11 | Petit gain retenu |
| Le même, vérifié sur cinq nouvelles graines | de +0,005 à +0,016 selon la graine | règle remplie | Gain confirmé sur de nouvelles graines |
| Moyenne de cinq graines | +0,009 [+0,004 ; +0,014] | oui, le 13/11 | Moyenner plusieurs entraînements stabilise un peu |
| Encodeurs entraînés avec les notes | −0,000 [−0,011 ; +0,010] | non | Les notes n'aident pas l'encodeur |
| Puissance par électrode | +0,000 [−0,011 ; +0,012] | non | Plus de détail spatial n'aide pas |
| Jeu externe BBBD en plus | −0,009 [−0,019 ; +0,001] (contre l'alignement retenu) | non | Un jeu externe n'aide pas |
| Seuil propre à chaque personne | +0,004 [−0,001 ; +0,008] | non | Pas de gain confirmé |
| Alignement trois fois plus long | −0,004 [−0,012 ; +0,005] | non | Pas de gain |
| Alignement entre personnes sur la même vidéo | −0,006 [−0,013 ; +0,001] | non | Pas de gain |
| Régression sur l'ordre des notes | +0,004 [−0,002 ; +0,010] | oui le 14/11, par décision de l'équipe | Gain non confirmé, retenu par choix de l'équipe |
| Moyenne avec la régression sur les mesures | +0,005 [−0,002 ; +0,013] | oui le 14/11, par décision de l'équipe | Gain non confirmé, retenu par choix de l'équipe |
| Objectif propre à chaque modalité | +0,000 [−0,009 ; +0,010] | non | Pas de gain |
| Modalité abandonnée au hasard | −0,008 [−0,016 ; +0,001] | non | Pas de gain |
| Corps lu 2 s après le cerveau | −0,003 [−0,012 ; +0,006] | non | Décaler le corps ne fait rien gagner |
| Cœur par HuBERT-ECG, figé | −0,000 [−0,009 ; +0,009] | non | Un encodeur cardiaque pré-entraîné n'aide pas |
| Cœur par HuBERT-ECG, deux couches réentraînées | −0,003 [−0,012 ; +0,007] | non | Même réentraîné, pas de gain |
| Cœur, respiration, peau pré-entraînés (HuBERT-ECG, Mantis), figés | +0,011 [−0,000 ; +0,022] | non (l'IC touche 0) | Gain possible mais non établi |
| Respiration et peau par Mantis, notre cœur | +0,001 [−0,008 ; +0,011] | non | Pas de gain |
| Les trois pré-entraînés, deux couches réentraînées | +0,006 [−0,005 ; +0,016] | non | Pas de gain |
| Les trois pré-entraînés, adaptateurs LoRA (rang 4) sur les deux mêmes couches | +0,009 [−0,001 ; +0,020] | non | Gain possible mais non établi |
| Fenêtres qui se recouvrent retirées des négatifs, choisi dans une boucle interne (gardé dans 11 groupes sur 25) | −0,001 [−0,007 ; +0,005] ; partout, pour information : −0,002 [−0,009 ; +0,005] | non | Pas de gain |

Trois changements de l'entraînement, jugés contre la référence réentraînée sur la carte graphique (0,551),
choisis pour chaque groupe dans une boucle interne sur les seuls participants d'entraînement :

| Changement | Gardé dans | Écart (score honnête) | Partout, pour information | Interprétation |
|---|---|---|---| --- |
| Montée puis cosinus du pas, décroissance des poids de 0,05 | 11 groupes sur 25 | −0,002 [−0,008 ; +0,005] | −0,003 [−0,011 ; +0,006] | Pas de gain |
| Négatifs pris dans toutes les sessions du lot, sauf même vidéo | 11 groupes sur 25 | +0,005 [−0,001 ; +0,010] | −0,003 [−0,010 ; +0,005] | Pas de gain établi |
| Perte sigmoïde (SigLIP) à la place de la perte softmax | 10 groupes sur 25 | −0,002 [−0,008 ; +0,004] | −0,005 [−0,014 ; +0,004] | Pas de gain |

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
Le modèle combiné est donc livré (20/11 ; ses régressions sont pondérées depuis, voir plus bas) : `model/combined.py`, entraîné par
`model/train_combined.py` sur tous les participants d'entraînement. Les poids de HuBERT-ECG et de
Mantis sont téléchargés au lancement ; sans eux, la chaîne livrée avant répond. Performance attendue :
0,561 (validation croisée, graines 1 à 5) ; aucune répétition générale sur des participants mis de côté.

**Combiner autrement les quatre modèles** (20/11, dix-septième et dix-huitième tests, règles écrites
avant dans `analysis/stack.py`, référence : le modèle combiné). Poids choisis dans une boucle interne :
−0,004 [−0,011 ; +0,003] sur les graines 1 à 5 et −0,001 [−0,008 ; +0,006] sur 6 à 10. Moyenne des
logits : −0,001 [−0,002 ; −0,000] et +0,000 [−0,001 ; +0,001]. **Aucune règle n'est remplie** ; la
moyenne simple reste livrée. Explication probable : avec des modèles faibles et corrélés, les poids
estimés ajoutent du bruit (`docs/STATE_OF_THE_ART.md`, partie 15).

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

**Essais pondérés par l'écart de la note à la médiane** (20/11, vingt-et-unième test, règle écrite avant
dans `analysis/stack.py`, référence : les mêmes quatre modèles sans pondération). Chaque essai
d'entraînement pèse |note − médiane de la personne| : +0,002 [−0,005 ; +0,008] sur les graines 1 à 5 et
+0,005 [−0,002 ; +0,012] sur 6 à 10. **La règle n'est pas remplie.**
**Livré quand même le 20/11, par décision de l'auteur et sans qu'une règle le demande**, comme l'ordre
des notes et la moyenne avec les mesures le 14/11 : `model/reweight_combined.py` garde les encodeurs du
modèle combiné et réajuste avec ces poids ses dix régressions, la régression sur les mesures et les arbres.
Performance attendue : celle du modèle combiné (0,561) ; le gain des poids n'est pas démontré.

**Réponse rapide de la conductance** (20/11, vingt-deuxième test, règle écrite avant dans
`analysis/stack.py`, référence : le modèle livré, essais pondérés). Une mesure de plus par essai, le pic
de la peau 1 à 6 s après le début moins la dernière seconde avant, dans la régression et les arbres :
−0,001 [−0,006 ; +0,004] sur les graines 1 à 5 et −0,000 [−0,006 ; +0,005] sur 6 à 10. **La règle n'est
pas remplie** ; les membres alignés lisent déjà toute la courbe de la peau.

**Entrées centrées par séance** (20/11, vingt-troisième test, règle écrite avant dans `analysis/stack.py`,
référence : le modèle livré). Les entrées des quatre modèles sont recentrées par séance au lieu de
l'être seulement par participant : −0,005 [−0,012 ; +0,001] sur les graines 1 à 5 et −0,005
[−0,011 ; +0,002] sur 6 à 10. **La règle n'est pas remplie** ; la moyenne d'une séance repose sur deux fois
moins d'essais, et le recentrage des probabilités par séance suffit.

**Place de la vidéo dans la séance** (21/11, vingt-quatrième test, règle écrite avant dans
`analysis/stack.py`, référence : le modèle livré). Une entrée de plus, le rang du début de l'essai dans sa
séance (de 0 à 1), lu dans l'enregistrement, sans la vidéo ni l'ordre de présentation masqué : +0,002
[−0,004 ; +0,007] sur les graines 1 à 5 et +0,005 [−0,001 ; +0,011] sur 6 à 10. **La règle n'est pas
remplie.** **Livrée quand même le 21/11, par décision de l'auteur et sans qu'une règle le demande** :
`place` entre dans la régression sur les mesures et les arbres du modèle combiné (`model/combined.py`,
`model/reweight_combined.py --place`). Ce gain éventuel ne vient pas du corps mais du déroulé de
l'expérience (habituation) : à dire dans l'article. Performance attendue inchangée (0,561).

**Contraste avec l'essai précédent** (21/11, vingt-cinquième test, règle écrite avant, référence : le
modèle livré). La probabilité devient p − λ × (p de l'essai précédent − médiane de la séance), λ choisi
dans une boucle interne : −0,003 [−0,006 ; 0,000] et −0,003 [−0,005 ; +0,000]. **La règle n'est pas
remplie** ; λ = 0 est choisi dans 8 groupes sur 10 : les notes ne dépendent pas de la vidéo précédente.

**Centrage partiel par séance** (21/11, vingt-sixième test, règle écrite avant dans `analysis/stack.py`,
référence : le modèle livré, avec la place). Les entrées vont une partie du chemin vers la moyenne de la
séance, x − a × moyenne de séance, a ∈ {0 ; 0,25 ; 0,5} choisi dans une boucle interne : −0,002
[−0,004 ; +0,000] sur les graines 1 à 5 et 0,000 sur 6 à 10 (a = 0 gardé dans 9 groupes sur 10). **La règle
n'est pas remplie** ; plus on recentre, plus le score baisse (a = 0,5 : 0,566 et 0,565). Les différences
entre les jours d'une personne portent de l'information ; le recentrage des probabilités par séance suffit.

**Recentrage partiel des probabilités par séance** (21/11, vingt-septième test, règle écrite avant dans
`analysis/stack.py`, référence : le modèle livré, avec la place). La probabilité est recentrée sur la
médiane de la personne, puis déplacée d'une part b de l'écart entre la médiane de la séance et celle de la
personne, b ∈ {0 ; 0,25 ; 0,5 ; 0,75 ; 1} choisi dans une boucle interne (b = 1 : le modèle livré). Graines
1 à 5 : 0,568 contre 0,568, écart 0,000 (b = 1 gardé partout) ; graines 6 à 10 : +0,002 [−0,001 ; +0,004]
(b = 0,5 à 0,75). **La règle n'est pas remplie.** Les notes varient bien d'une séance à l'autre (écart-type
de la part d'essais élevés par séance : 0,095, contre 0,077 par le seul hasard), mais les signaux du corps ne
prédisent pas assez cet écart pour qu'on s'en serve : ce qu'on peut tirer de la séance, le modèle livré le
fait déjà.

**Recentrage par séance réduit selon sa taille** (21/11, vingt-huitième test, règle écrite avant dans
`analysis/stack.py`, après une recherche dans la littérature : la correction des effets de lot, ComBat,
Johnson et al. 2007, réduit le décalage de chaque lot selon sa fiabilité). La part de séance du
recentrage vaut n ÷ (n + k), n le nombre d'essais de la séance, k ∈ {0 ; 4 ; 8 ; 16 ; 32} choisi dans une
boucle interne (k = 0 : le modèle livré). Graines 1 à 5 : −0,001 [−0,002 ; −0,000] (k = 0 gardé dans 4
groupes sur 5) ; graines 6 à 10 : +0,002 [−0,001 ; +0,005] (k = 32, 16, 32, 16, 32). **La règle n'est pas
remplie.** Livré quand même le 21/11, par décision de l'auteur, avec k = 32 (`model/combined.py`) ; la
performance attendue reste celle du modèle combiné.

**Lissage entre essais voisins** (21/11, vingt-neuvième et trentième tests, règles écrites avant dans
`analysis/stack.py`). Centrées sur la personne et la séance, les notes de deux essais consécutifs
corrèlent à 0,115, contre −0,03 [−0,05 ; −0,01] quand on mélange leur ordre ; cela ne vaut que pour les
voisins directs à moins de deux minutes (0,02 à deux essais de distance). La probabilité moyenne est
mêlée à celle de ses voisins, (1 − l) × p + l × moyenne des voisins, avant le recentrage :
- l choisi dans une boucle interne parmi {0 ; 0,1 ; 0,2 ; 0,3 ; 0,4} : −0,002 [−0,006 ; +0,002] (graines
  1 à 5) et +0,003 [−0,001 ; +0,007] (6 à 10, l = 0,1 dans chaque groupe) ;
- l = 0,1 fixé (la valeur de 6 à 10), voisins à moins de 120 s : 0,000 [−0,004 ; +0,003] (1 à 5, la vraie
  vérification) et +0,004 [−0,000 ; +0,007] (6 à 10).

**La règle n'est pas remplie.** La seconde version est livrée quand même le 21/11, par décision de
l'auteur (`model/combined.py`) ; la performance attendue reste celle du modèle combiné.

**Fenêtres décalées** (21/11, trente et unième test, règle écrite avant dans `analysis/stack.py`).
Toutes les graines sont réentraînées (`analysis/pretrain_seeds.py --tta`) ; l'entrée de chaque
régression est la moyenne des représentations de la fenêtre de l'essai et de ses copies décalées de −2,
−1, +1 et +2 s (augmentation au moment du test). Contre la même référence sur les graines d'avant :
−0,002 [−0,008 ; +0,004] (graines 1 à 5) et +0,003 [−0,003 ; +0,009] (6 à 10). **La règle n'est pas
remplie.** Comme pour les quatre tests précédents, la série 6 à 10 gagne un peu et la série 1 à 5 perd un
peu, ici sans aucune valeur choisie sur l'une des deux : l'écart entre les séries tient à leurs graines.

**Alignement transductif** (21/11, trente-deuxième test, règle écrite avant dans `analysis/stack.py`).
L'alignement des quatre signaux ne lit aucune note ; il voit ici aussi les séances des personnes à
prédire de chaque groupe (`analysis/pretrain_seeds.py --transductive`), leurs notes restant non lues et
les régressions ajustées sur les personnes d'entraînement. Toutes les graines sont réentraînées : −0,004
[−0,009 ; +0,002] (graines 1 à 5) et −0,003 [−0,008 ; +0,002] (6 à 10). **La règle n'est pas remplie** ;
les deux séries baissent un peu. Le livrer aurait demandé d'entraîner les encodeurs sur la plateforme.

**Valence et dominance en appoint** (21/11, trente-troisième test, règle écrite avant dans
`analysis/stack.py`). Pour chaque modèle à représentations, deux régressions prédisent la valence et la
dominance (centrées sur la personne, hors groupe pour les essais d'entraînement), et ces deux
prédictions s'ajoutent aux entrées de la régression de l'arousal. −0,001 [−0,002 ; +0,001] (graines 1 à
5) et +0,000 [−0,001 ; +0,001] (6 à 10). **La règle n'est pas remplie** ; les intervalles étroits
montrent un effet nul, pas un gain masqué par le bruit.

**Essais notés des participants d'exploration** (22/11, trente-quatrième test, règle écrite avant dans
`analysis/stack.py`). Les essais notés des participants d'exploration (3 051 essais, 63 personnes,
données de la compétition) s'ajoutent aux essais d'entraînement de chaque régression ; ils ne sont
jamais prédits ni notés, et le score porte sur les mêmes essais de confirmation. Les graines sont
réentraînées pour garder leurs représentations, avec et sans ces essais sur les mêmes encodeurs :
+0,002 [−0,006 ; +0,009] (graines 1 à 5) et −0,005 [−0,011 ; +0,002] (6 à 10). **La règle n'est pas
remplie.**

**Règle pic-fin** (22/11, trente-cinquième test, règle écrite avant dans `analysis/stack.py`). La note
donnée après un épisode suit surtout son moment le plus fort et sa fin (règle pic-fin de Kahneman), et le
corps répond à la vidéo avec quelques secondes de retard. L'entrée de chaque régression devient la
moyenne d'un pic (le maximum, dimension par dimension, des représentations des fenêtres décalées de 0,
+2 et +4 s) et d'une fin (la fenêtre décalée de +4 s), les encodeurs restant entraînés comme avant :
+0,002 [−0,005 ; +0,008] (graines 1 à 5) et +0,002 [−0,005 ; +0,010] (6 à 10). **La règle n'est pas
remplie** ; les deux séries montent un peu, sans intervalle qui exclut zéro. **Livré par décision de
l'auteur** (22/11) : les encodeurs du modèle livré sont gardés, seules les régressions des dix membres
sont réajustées sur ce résumé (`model/reweight_combined.py --peak-end`), et la prédiction lit les
fenêtres décalées de chaque essai. La performance attendue reste celle du modèle combiné.

**Variantes du résumé pic-fin** (22/11, trente-sixième test, règle écrite avant dans `analysis/stack.py`).
Les graines sont réentraînées une fois en gardant les représentations de chaque fenêtre décalée ; dix
résumés en sont tirés : a × pic + (1 − a) × fin, la fin à +4 ou +6 s, a dans {0 ; ¼ ; ½ ; ¾ ; 1}. La
meilleure variante sur les graines 1 à 5 est la version livrée (fin à +4 s, a = ½), +0,005 [−0,001 ;
+0,011] ; sur les graines 6 à 10 elle donne −0,000 [−0,008 ; +0,007]. **La règle n'est pas remplie** ; la
meilleure variante sur 6 à 10 (pic seul, +0,005) est parmi les plus faibles sur 1 à 5. Les mêmes graines
réentraînées donnent un écart différent de celui du trente-cinquième test (+0,002 sur 6 à 10) : le gain
du pic-fin tient surtout au bruit d'entraînement. La version livrée est gardée par décision de l'auteur.

**Changement après la vidéo** (22/11, trente-septième test, règle écrite avant dans `analysis/stack.py`).
Quatre mesures du corps sont ajoutées à `logistic` et `boosting` : la fenêtre des 10 s après la vidéo
moins le repos d'avant, pour la fréquence cardiaque, la fréquence et l'amplitude respiratoires et le
niveau tonique de la peau, avec les règles de qualité de chaque signal. Écart contre `position` :
−0,001 [−0,006 ; +0,006] sur les graines 1 à 5, −0,003 [−0,009 ; +0,004] sur les graines 6 à 10.
**La règle n'est pas remplie** ; le modèle livré reste inchangé.

**Phase au début de la vidéo** (23/11, trente-huitième test, règle écrite avant dans `analysis/stack.py`).
Quatre mesures sont ajoutées à `logistic` et `boosting` : le cosinus et le sinus de la phase
respiratoire et de la phase cardiaque au début de chaque vidéo. Écart contre `position` : −0,004
[−0,008 ; +0,001] sur les graines 1 à 5, −0,006 [−0,011 ; −0,001] sur les graines 6 à 10. **La règle
n'est pas remplie**, et ces mesures font baisser le score ; le modèle livré reste inchangé.

**Apprendre des participants qui se ressemblent** (23/11, trente-neuvième test, règle écrite avant dans
`analysis/stack.py`). Pour chaque participant à prédire, les quatre modèles sont réajustés en donnant plus
de poids aux participants d'entraînement dont le profil lui ressemble. Le profil est l'écart type de
chaque mesure du corps, sans aucune note. Écart contre `position` : −0,004 [−0,011 ; +0,003] sur les
graines 1 à 5, +0,002 [−0,006 ; +0,008] sur les graines 6 à 10. **La règle n'est pas remplie** ; le
modèle livré reste inchangé.

**Auto-apprentissage sur le participant à prédire** (23/11, quarantième test, règle écrite avant dans
`analysis/stack.py`). Les deux modèles sur les plongements prédisent d'abord le participant, puis sont
réajustés une fois en ajoutant ses essais les plus sûrs (20 % en haut, 20 % en bas, en nombres égaux,
poids 0,3) avec l'étiquette prédite ; aucune de ses notes n'est lue. Écart contre `position` : −0,001
[−0,002 ; +0,000] sur les graines 1 à 5, 0,000 [−0,001 ; +0,001] sur les graines 6 à 10. **La règle
n'est pas remplie** ; le modèle livré reste inchangé.

**Sens fixés par la littérature** (24/11, quarante et unième test, règle écrite avant dans
`analysis/stack.py`, idée venue d'un système de raisonnement par arguments). Dans la régression et les
arbres sur les mesures, la réponse de la peau et la dilatation de la pupille ne peuvent que faire monter
la probabilité d'un arousal haut, comme le dit la littérature (Lang et al. 1993 ; Bradley et al. 2001,
2008 ; Kreibig 2010) ; les autres mesures restent libres. Écart contre `position` : −0,000
[−0,005 ; +0,004] sur les graines 1 à 5 et le même sur 6 à 10 : seuls les deux modèles sur les mesures
changent, et leurs groupes ne dépendent pas des graines, donc les deux séries ne sont pas indépendantes
pour ce test. **La règle n'est pas remplie** ; le modèle livré reste inchangé.

**Une architecture prédictive à plongements joints (JEPA)** (24/11, quarante-deuxième test, règle écrite
avant dans `analysis/stack.py`, réglages tirés de la partie 17 de `docs/STATE_OF_THE_ART.md`). Les mêmes
encodeurs que l'alignement contrastif, entraînés autrement (`analysis/jepa.py`) : pour chaque signal, un
prédicteur lit la moyenne des plongements des autres signaux de la même fenêtre et prédit le plongement
d'un encodeur cible, moyenne glissante du sien (0,99 vers 1) ; pas d'exemples négatifs. Aucun
effondrement : l'écart-type le plus bas des plongements est 0,026 (seuil 0,018), donc pas de terme de
variance. Ajouté comme cinquième membre de `position` : +0,001 [−0,004 ; +0,006] sur les graines 1 à 5,
−0,002 [−0,007 ; +0,003] sur les graines 6 à 10. Seul, le membre JEPA fait moins bien que le membre
contrastif : −0,009 [−0,019 ; +0,002] et −0,004 [−0,013 ; +0,005]. Avec environ 2 200 pas par pli, bien
moins que les 5 000 à 10 000 des JEPA publiées sur ces signaux, ce résultat était attendu. **La règle
n'est pas remplie** ; le modèle livré reste inchangé.

**La même JEPA, entraînée quatre fois plus longtemps** (24/11, quarante-troisième test, règle écrite
avant dans `analysis/stack.py`). Seul le nombre d'époques change, 40 → 160, soit environ 8 800 pas par
pli, dans la plage où les JEPA publiées ont fait l'essentiel de leur gain ; deuxième essai sur la même
idée, aucune troisième durée ne sera essayée. Pas d'effondrement (écart-type le plus bas 0,048 au lieu de
0,026 : les plongements s'étalent davantage). Cinquième membre de `position` : +0,001 [−0,004 ; +0,006]
sur les graines 1 à 5, +0,000 [−0,005 ; +0,006] sur les graines 6 à 10. Seul, le membre JEPA reste sous
le membre contrastif : −0,004 [−0,013 ; +0,005] et −0,005 [−0,015 ; +0,004] (0,546 → 0,550 et
0,549 → 0,548 par rapport à 40 époques). **La règle n'est pas remplie.** Décision de l'auteur, le
même jour, sans règle qui la demande : ce cinquième membre est livré quand même (cinq membres, graines 1
à 5, 160 époques, `model/reweight_combined.py --jepa`), comme les poids des essais ou la place dans la
séance ; la performance attendue reste celle du modèle combiné.
Entraîner plus longtemps ne suffit donc pas : à notre échelle, prédire une modalité à partir des autres
n'apprend rien que l'alignement contrastif n'apprenne déjà.

**Un alignement contrastif et prédictif** (24/11, quarante-quatrième test, règle écrite avant dans
`analysis/stack.py`). Plutôt qu'un membre à part, la prédiction de la JEPA façonne les encodeurs
contrastifs eux-mêmes : ils sont entraînés sur la somme, poids 1 chacun, de la perte contrastive et de la
perte prédictive, comme SLIP ajoute une perte auto-supervisée à celle de CLIP (Mu et al. 2022) ; 40
époques. Le candidat est `position` avec ces encodeurs à la place de ceux de l'alignement (quatre
membres). Pas d'effondrement. Écart contre `position` : −0,002 [−0,006 ; +0,003] sur les graines 1 à 5,
+0,000 [−0,004 ; +0,005] sur les graines 6 à 10 ; seul, le membre hybride fait 0,547 contre 0,551 pour
l'alignement contrastif (graines 1 à 5). **La règle n'est pas remplie** ; le modèle livré reste inchangé.
C'était le dernier essai sur la JEPA, comme la règle le prévoyait : trois formes (membre à part, entraîné
quatre fois plus longtemps, mêlé à l'alignement), aucune ne fait mieux que l'alignement contrastif seul.

**La lisibilité du corps est-elle un trait de la personne ?** (23/11, exploratoire, règle écrite avant
dans `analysis/readability.py`). La lisibilité d'une séance est la corrélation de Spearman, entre ses
essais notés, de la probabilité hors-pli du modèle `position` et de la note d'arousal. Si elle se
retrouvait d'un jour à l'autre, une partie de l'erreur du modèle serait une différence entre personnes
(intéroception) plutôt que du bruit.
- Confirmation : 57 participants ont une séance valide (au moins 10 essais notés) les deux jours.
  Seuls 72 participants ont des essais notés deux jours, car un essai noté demande tous les signaux.
  Corrélation jour 1 / jour 2 : −0,13 [−0,37 ; +0,13], p = 0,82.
  - Avec les contrôles (écart type des notes, part d'essais aux signaux valides, nombre d'essais) :
    −0,07 [−0,32 ; +0,17].
  - Contrôle négatif (prédictions mélangées dans chaque séance) : −0,10.
  - La plus petite corrélation détectable avec 57 paires est 0,33.
- Réplication sur les participants d'exploration : 17 paires, +0,50 [−0,06 ; +0,85], p = 0,02. Le
  modèle livré n'a pas pu lire leurs enregistrements bruts (absents du disque) ; leurs prédictions
  viennent des fichiers de graines du trente-quatrième test, dont les encodeurs n'ont lu aucune de leurs
  notes, avec les quatre membres de `position` ajustés sur la confirmation.
- Exploratoire : lien avec l'âge −0,10 (p = 0,15) ; femmes moins hommes −0,04 [−0,09 ; +0,005].

**La règle n'est pas remplie.** Sur la confirmation, rien n'indique un trait stable. La petite
réplication va dans l'autre sens, mais son intervalle contient zéro. Avec ces effectifs, une stabilité
modeste (sous 0,33) ne peut être ni montrée ni exclue.

**Le plafond du score** (23/11, exploratoire et descriptif, choix écrits avant dans `analysis/ceiling.py`).
Les notes sont centrées par personne (participants de confirmation).
- Corrélation entre les notes de deux vidéos sœurs (même thème) :
  - vues le même jour : 0,58 [0,55 ; 0,61], 9 921 paires ;
  - vues des jours différents : 0,53 [0,49 ; 0,57], 8 747 paires, 177 participants.

  L'état du jour pèse peu : environ la moitié de la variance d'une note est fiable.
- Un prédicteur parfait de cette part fiable atteindrait une exactitude équilibrée d'environ 0,75
  [0,73 ; 0,76] (simulation).
- Part de la variance des notes centrées :
  - la note moyenne de la vidéo chez les autres participants (le repère, jamais une entrée) : 0,34 ;
  - le modèle du corps : 0,04, pour une exactitude équilibrée de 0,567.

La part fiable de la note est surtout ce que le contenu fait ressentir à tous. Le corps en lit environ
un douzième. Comme les vidéos sœurs partagent leur contenu, 0,75 est le plafond d'un modèle qui
connaîtrait ce contenu. Celui d'un modèle du corps seul n'est pas connu, et peut être plus bas.

**Le corps lit-il le contenu ou la personne ?** (24/11, exploratoire, règle écrite avant dans
`analysis/components.py`). La note centrée de chaque essai noté est découpée en deux parts :
- la part partagée : la note moyenne de la même vidéo chez les autres participants de confirmation,
  sans la personne prédite ;
- la part personnelle : l'écart de la personne à ce consensus.

La vidéo n'entre jamais dans un modèle : elle sert seulement à découper la note après coup. Les
corrélations de la probabilité hors-pli de `position` avec chaque part sont calculées sur 10 247
essais et 215 participants :

| | Part partagée | Part personnelle | Écart |
|---|---|---|---|
| Graines 1 à 5 | 0,26 [0,23 ; 0,28] | 0,06 [0,04 ; 0,08] | +0,20 [+0,17 ; +0,23] |
| Graines 6 à 10 | 0,25 [0,23 ; 0,27] | 0,07 [0,04 ; 0,09] | +0,18 [+0,15 ; +0,22] |

**Verdict de la règle : le corps suit surtout la part partagée.** Il lit surtout ce que la vidéo fait
ressentir à tous ; il capte aussi un peu l'écart personnel, dont la corrélation est petite mais exclut
zéro. La part personnelle contient le bruit de la note (environ la moitié de la note centrée, d'après
les vidéos sœurs) ; même corrigée de ce bruit, sa corrélation resterait proche de 0,1, loin de 0,25.
Limite : la part partagée peut aussi refléter des propriétés physiques des vidéos (luminosité, son),
auxquelles la pupille et le cœur répondent sans émotion ; ce test ne les sépare pas de l'arousal ressenti.

**Comparaison avec l'état de l'art** (24/11, recherche ciblée, pas une revue exhaustive).
- Score : en laissant chaque sujet de côté, l'arousal se prédit entre 0,52 et 0,57 sur DEAP et entre
  0,56 et 0,60 sur AMIGOS, souvent sans battre une réponse triviale (revue de 2025, arXiv 2505.18175).
  Notre 0,567 est dans cette norme. Le partage des notes de chaque personne à sa médiane fixe le hasard
  à 0,5 et évite ce piège.
- Lisibilité : la littérature parle de cohérence entre le vécu et la physiologie (Mauss et al. 2005 ;
  Brown et al. 2020). Elle est modeste en moyenne et varie entre personnes. Dans ce que nous avons
  trouvé, aucune étude ne teste sa stabilité d'un jour à l'autre. La fidélité test-retest des tâches de
  détection des battements va de 0,41 à 0,88, et des travaux récents décrivent des fluctuations d'état.
  Limite : ces études corrèlent des séries continues ; nous corrélons une vingtaine d'essais par séance
  (erreur type d'environ 0,2 par lisibilité), ce qui atténue toute stabilité réelle. Le nul peut venir
  de la mesure ; des notes continues seraient nécessaires.
- Plafond : la méthode est une forme du plafond de bruit des neurosciences (Lage-Castellanos et al.
  2019, par moitiés ou simulation), dont les estimateurs tendent à sous-estimer le vrai plafond. Les
  vidéos sœurs n'étant pas la même vidéo, 0,75 est sans doute une borne basse pour un modèle qui
  connaîtrait le contenu. Une réanalyse des notes de films d'Ekman (1980) montre un arousal moins
  partagé que la valence ; ici, deux tiers de la note centrée restent propres à la personne.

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

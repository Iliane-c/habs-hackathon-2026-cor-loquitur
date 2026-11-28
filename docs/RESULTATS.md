# Résultats chiffrés (du 11 au 25 novembre 2026)

Ce document rassemble les chiffres importants des fichiers de résultats de `out/confirmation/` et de
`out/faced/`, qui restent hors du dépôt. Il ne contient que des valeurs agrégées : aucune valeur d'un
participant, d'une session ou d'un essai isolé.

Chaque résultat est noté avec sa règle de décision, écrite avant le calcul ; le README principal et
`analysis/reproduce/README.md` en donnent l'essentiel en anglais.

Lecture :
- **Confirmatoire** : H1 à H3, testées une seule fois le 11/11, code figé au commit `faa3815`.
- **Exploratoire** : tout le reste, lancé après. Chaque script a écrit sa règle de décision avant de
  regarder le résultat, mais ces analyses restent exploratoires.
- Les intervalles sont des intervalles de confiance à 95 %. « IC » = intervalle de confiance.
- Sauf mention contraire, un coefficient β de l'exposant est la variation de l'exposant EEG pour un point
  de note, à l'intérieur de chaque personne.

## 1. Les données utilisées

| | Valeur | Interprétation |
|---|---| --- |
| Participants de confirmation | 253 (63 autres en exploration) | Les hypothèses sont testées sur un groupe jamais regardé pendant l'exploration |
| Sessions de confirmation extraites | 418 sur 425 (7 exclues : enregistrées à 998 ou 999 Hz) | Presque toutes les séances sont utilisables |
| Sessions nettoyées de l'artefact cardiaque | 50 (30 participants) | Le contrôle H2 repose sur un sous-groupe : sa conclusion vaut pour ces 30 personnes |
| Essais exclus par les règles cardiaques | 1 307 essais, 20 sessions | Les essais au cœur illisible sont retirés avant H3, selon une règle fixée à l'avance |
| Variance de la note d'arousal | 8,7 % entre personnes, 31,6 % due à la vidéo, 59,7 % résiduelle | Un tiers de l'intensité notée est fixé par la vidéo ; 60 % dépend du moment (la personne face à cette vidéo, ce jour-là, et le bruit de notation) |
| Variance de la note de valence | 1,7 % entre personnes, 72,8 % due à la vidéo, 25,4 % résiduelle | L'agrément d'une vidéo fait presque consensus : c'est surtout la vidéo qui le fixe |
| Vidéos | 252 dans l'ensemble de confirmation | Presque toutes les vidéos du jeu sont représentées |

## 2. Résultats confirmatoires (H1 à H3)

| Hypothèse | Estimation | IC 95 % | p | Essais / personnes | Décision | Interprétation |
|---|---|---|---|---|---| --- |
| **H1** : l'exposant suit l'arousal noté, dans chaque personne | β = +0,0049 | [+0,0014 ; +0,0084] | 0,007 | 15 333 / 241 | **Confirmée** | Quand une personne note un clip plus intense que d'habitude, son spectre EEG devient très légèrement plus raide. Réel mais minuscule, et fragile (BF01 = 3,2 penche vers l'absence d'effet) |
| H1, effet de la valence (même modèle) | β = −0,0041 | [−0,0078 ; −0,0005] | 0,027 | 15 333 / 241 | — | Plus le clip est agréable, plus le spectre est plat : l'exposant suit aussi l'agrément |
| **H1b** : plus avec l'arousal qu'avec la valence | différence = +0,0008 | [−0,0044 ; +0,0059] | — | 15 333 / 241 | **Non confirmée** | L'exposant n'est pas un marqueur spécifique de l'intensité : il réagit autant à l'agrément |
| **H2a** : H1 sur les sessions nettoyées, avant nettoyage | β = +0,0141 | [+0,0053 ; +0,0230] | 0,002 | 1 831 / 30 | — | Sur les séances où le cœur fuit le plus dans l'EEG, l'effet existe avant nettoyage… |
| **H2a** : H1 sur les sessions nettoyées, après nettoyage | β = +0,0134 | [+0,0065 ; +0,0202] | 0,0001 | 1 831 / 30 | — | … et reste le même après : il ne vient pas du champ électrique du cœur |
| **H2b** : H1 avec la fuite cardiaque et la fréquence cardiaque en covariables | β = +0,0061 | [+0,0025 ; +0,0098] | 0,001 | 14 011 / 229 | — | Même en tenant compte de la fuite et du rythme cardiaque, l'effet reste : H1 n'est pas un artefact cardiaque |
| **H2** (les deux contrôles) | | | | | **Confirmée** | H1 survit aux deux contrôles de l'artefact cardiaque |
| H2c : 20 électrodes les moins contaminées | non faisable | | | | les tables ne gardent que des moyennes par région | Contrôle impossible avec ces tables, à citer comme limite |
| **H3** : l'exposant et la réponse cardiaque covarient | β = +0,0050 par bpm | [+0,0029 ; +0,0071] | 3 × 10⁻⁶ | 19 160 / 242 | — | Quand le cœur d'une personne accélère pendant un clip, son exposant monte avec lui. Le résultat le plus solide (BF01 = 0,004 : environ 250 fois plus compatible avec un effet) |
| H3, témoin « même vidéo, autre personne » (200 permutations) | β = +0,0044 | | 0,005 | 19 160 / 242 | — | Associer le cerveau d'une personne au cœur d'une autre ayant vu le même clip donne un lien plus faible : le couplage est propre à la personne, pas seulement causé par la vidéo |
| **H3** (les deux conditions) | | | | | **Confirmée** | Le couplage cerveau-cœur est établi |

Facteurs de Bayes (BF01, plus petit = plus en faveur de l'effet) :
- H1 : BF01 = 3,2, donc un peu en faveur de l'absence d'effet, malgré p = 0,007 ;
- H2a après nettoyage : 0,03 ;
- H3 : 0,004.

Taille de l'effet H1 : +0,0107 unité d'exposant par écart type de l'arousal centré par personne,
IC [+0,0030 ; +0,0184]. C'est un petit effet.

Puissance et erreurs de type S et M (Gelman et Carlin, `analysis/multiplicity.py`) :

| | Effet vrai supposé | Puissance | Exagération attendue | Interprétation |
|---|---|---|---| --- |
| H1 | égal à l'estimation | 0,78 | ×1,14 | Si l'effet vrai vaut l'estimation, on avait 78 % de chances de le voir, et l'estimation est à peine gonflée |
| H1 | moitié de l'estimation | 0,27 | ×1,89 | S'il est deux fois plus petit, on n'avait que 27 % de chances de le voir, et l'estimation serait gonflée d'environ 1,9 fois |
| H1 | quart de l'estimation | 0,10 | ×3,57 | S'il est quatre fois plus petit, la détection relevait surtout de la chance |
| H3 | égal à l'estimation | 0,997 | ×1,00 | H3 était presque certain d'être détecté : son estimation est fiable |
| H3 | moitié de l'estimation | 0,65 | ×1,24 | Même deux fois plus petit, H3 resterait souvent détecté |

## 3. Réplication de H1 sur FACED (exploratoire)

FACED : Chen et al. 2023, *Scientific Data* 10, 740, doi:10.1038/s41597-023-02650-w ; Synapse syn50614194 ;
copie BIDS NEMAR nm000112 (CC-BY-4.0). Modèle lancé une seule fois le 12/11, même mesure et même modèle
que H1.

| | Estimation | IC 95 % | p | Interprétation |
|---|---|---|---| --- |
| FACED, arousal (123 personnes, 3 444 essais) | β = −0,0004 | [−0,0053 ; +0,0046] | 0,88 | Sur un autre jeu (autres personnes, vidéos, matériel), l'effet de l'arousal disparaît |
| FACED, arousal, standardisé | −0,0007 | [−0,0095 ; +0,0082] | | Même conclusion en unités comparables |
| HABS, arousal, standardisé | +0,0107 | [+0,0030 ; +0,0184] | | Rappel de l'effet dans HABS, dans les mêmes unités |
| FACED, valence | β = −0,0052 | [−0,0095 ; −0,0009] | 0,018 | L'effet de la valence se retrouve, avec le même signe que dans HABS : c'est peut-être lui le plus général |
| HABS et FACED combinés | +0,0058 | [−0,00002 ; +0,0116] | 0,051 | Les deux jeux réunis : l'effet est à la limite de la significativité |
| Différence HABS − FACED | z = −1,89 | | 0,058 | Les deux jeux ne sont pas franchement incompatibles : avec un effet aussi petit, un échec de réplication est attendu assez souvent |

**Décision écrite avant : « incohérent ».** H1 ne se retrouve pas dans FACED. L'effet de la valence, lui,
a le même signe dans les deux jeux. Aucune région de FACED ne montre d'effet de l'arousal (frontale,
centrale, postérieure, premières 10 s : tous les IC contiennent 0).

## 4. Robustesse de H1 et H3 (exploratoire)

| Question | H1 (β de l'arousal) | H3 (β de la fréquence cardiaque) | Interprétation |
|---|---|---| --- |
| Sans contrôle (rappel) | +0,0049 [+0,0014 ; +0,0084] | +0,0050 [+0,0029 ; +0,0071] | Point de départ des contrôles |
| Avec la respiration en covariable | +0,0054 [+0,0019 ; +0,0090] | +0,0046 [+0,0025 ; +0,0068] | La respiration n'explique ni H1 ni H3 |
| Avec les oscillations (thêta, alpha, bêta) | +0,0048 [+0,0014 ; +0,0082] | +0,0054 [+0,0034 ; +0,0075] | Les oscillations classiques n'expliquent rien : c'est bien la pente du fond qui compte |
| Avec les clignements et saccades | +0,0050 [+0,0015 ; +0,0086] | +0,0049 [+0,0028 ; +0,0070] | Les mouvements des yeux n'expliquent rien |
| Avec la méthode FOOOF au lieu de la régression figée | +0,0049 [+0,0016 ; +0,0083] | | Une autre méthode de calcul de la pente donne le même résultat |
| Exposant avant la vidéo (le lien ne peut pas y être une réaction) | −0,0012 [−0,0041 ; +0,0018] | | Avant le clip, rien : le lien est une réaction au clip, pas un état préexistant |
| Exposant pendant moins avant la vidéo | +0,0057 [+0,0020 ; +0,0094] | | Le changement par rapport à avant le clip suit aussi l'arousal |
| Exposant pendant, ajusté sur celui d'avant | +0,0052 [+0,0019 ; +0,0085] | | Même en tenant compte de l'état d'avant, l'effet reste |
| Placebo : note de l'essai précédent | −0,0025 [−0,0055 ; +0,0006] | | La note du clip précédent ne prédit rien : ce n'est pas une dérive lente |
| Placebo : note de l'essai suivant | +0,0008 [−0,0023 ; +0,0039] | | La note du clip suivant ne prédit rien : ce n'est pas une habitude de notation |
| Note de l'essai, avec les deux voisines | +0,0059 [+0,0020 ; +0,0098] | | L'effet appartient bien à la note du clip regardé |
| Arousal au carré (notes extrêmes) | +0,0006 [−0,0006 ; +0,0017] | | Pas d'effet propre aux notes extrêmes : le lien est à peu près linéaire |
| Pente pour les vidéos déplaisantes en plus | +0,0009 [−0,0050 ; +0,0069] | | Le lien n'est pas différent pour les clips déplaisants |
| Hétérogénéité entre les 5 cohortes | p = 0,35 | p = 0,37 | Les 5 cohortes donnent des résultats compatibles |
| Interaction avec le jour d'enregistrement | −0,0010 [−0,0059 ; +0,0040] | +0,0004 [−0,0023 ; +0,0032] | Le lien ne change pas d'un jour d'enregistrement à l'autre |
| Sessions nettoyées, avant / après | | +0,0042 [−0,0024 ; +0,0107] / +0,0034 [−0,0031 ; +0,0098] (2 440 essais) | Trop peu d'essais nettoyés pour conclure sur H3 dans ce sous-groupe |
| Interaction avec la fuite cardiaque | | −0,0005 [−0,0024 ; +0,0013] | L'importance de la fuite cardiaque ne change pas H3 |
| H3 extrapolé à une fuite nulle | | +0,0057 [+0,0025 ; +0,0088] | Sans aucune fuite, H3 serait le même |
| Sessions à fuite faible / forte | | +0,0060 [+0,0034 ; +0,0085] / +0,0061 [+0,0031 ; +0,0091] | H3 est identique dans les séances peu et très contaminées |
| Lien au niveau des vidéos (une moyenne par vidéo) | | −0,0002 [−0,0090 ; +0,0087] | Les clips qui accélèrent les cœurs en moyenne ne raidissent pas les spectres en moyenne : le couplage se joue dans les fluctuations de chaque personne |

À retenir :
- H1 tient avec tous les contrôles. Il n'existe pas avant la vidéo, et ne suit pas la note des essais
  voisins.
- H3 ne dépend pas de la fuite cardiaque, mais n'existe pas au niveau des vidéos. Sur les sessions
  nettoyées, il y a trop peu d'essais pour conclure.

Par région, H1 donne : frontale +0,0058 [+0,0018 ; +0,0097], centrale +0,0045 [+0,0009 ; +0,0081],
postérieure +0,0047 [+0,0012 ; +0,0082].

## 5. L'exposant au-delà des signaux du corps (exploratoire)

Coefficients en points de note par écart type du signal (centré par personne), effet fixe vidéo.

| Signal | Arousal, seul | Arousal, avec tous les signaux | Valence, seul | Interprétation |
|---|---|---|---| --- |
| **Exposant EEG** | +0,052 [+0,023 ; +0,081] | **+0,087 [+0,052 ; +0,122]** | −0,026 [−0,048 ; −0,005] | L'exposant porte une information sur l'intensité que le corps n'a pas ; elle ressort même mieux une fois le corps pris en compte |
| Pupille | −0,007 [−0,035 ; +0,022] | −0,006 [−0,040 ; +0,028] | +0,005 [−0,016 ; +0,026] | La pupille n'apporte rien à l'intérieur d'une personne |
| Conductance de la peau | +0,036 [+0,004 ; +0,068] | +0,029 [−0,006 ; +0,064] | −0,037 [−0,061 ; −0,012] | La peau suit un peu l'intensité, mais n'apporte presque plus rien une fois les autres signaux pris en compte |
| Fréquence cardiaque | −0,013 [−0,043 ; +0,018] | −0,017 [−0,053 ; +0,018] | +0,020 [−0,003 ; +0,043] | Le rythme cardiaque ne suit pas la note à l'intérieur d'une personne |
| Fréquence respiratoire | +0,019 [−0,010 ; +0,048] | +0,025 [−0,009 ; +0,059] | +0,024 [+0,003 ; +0,046] | La respiration ne suit pas l'intensité, mais un peu l'agrément |
| Amplitude respiratoire | +0,007 [−0,023 ; +0,036] | −0,020 [−0,054 ; +0,015] | +0,019 [−0,003 ; +0,041] | L'amplitude respiratoire n'apporte rien |

Le gain de l'exposant au-delà du corps (10 429 essais) résiste à la correction de Holm sur tous les tests
(p = 10⁻⁶). Gain par région : frontale +0,099, centrale +0,078, postérieure +0,077.

**Au niveau des vidéos** (une moyenne par vidéo), ce sont la conductance (+0,066 [+0,043 ; +0,088]) et la
fréquence respiratoire (+0,051 [+0,033 ; +0,068]) qui suivent l'arousal, pas l'exposant (−0,010
[−0,029 ; +0,009]).

La respiration ne suit pas l'arousal à l'intérieur des personnes (fréquence +0,026 [−0,012 ; +0,064]).

## 6. Couplage cerveau-cœur (exploratoire)

| Analyse | Résultat | Interprétation |
|---|---| --- |
| Le cerveau prédit le cœur (R² hors échantillon, 14 004 essais, 229 personnes) | R² = 0,050 ; témoin entre vidéos p = 0,01 | Chez des personnes jamais vues, le cerveau prédit 5 % des variations du rythme cardiaque : peu, mais au-dessus du hasard |
| Le cœur prédit le cerveau | R² = 0,003 ; témoin p = 0,01 | Dans l'autre sens, presque rien (0,3 %) |
| Sens cerveau → cœur moins cœur → cerveau | +0,047 [+0,036 ; +0,059] | L'information circule mieux du cerveau vers le cœur que l'inverse |
| Le couplage cerveau → cœur change-t-il avec l'arousal ? | R² plus haut de +0,021 [+0,004 ; +0,039] pour les essais d'arousal élevé | Le lien est un peu plus fort quand l'émotion est intense |
| Les mêmes, sans le muscle (EMG retiré des deux côtés) | R² = 0,008 et 0,013 ; sens : −0,005 [−0,011 ; +0,001] ; arousal : IC contient 0 | Une fois la tension musculaire retirée, l'essentiel disparaît : le « couplage » passait surtout par les muscles, visibles dans l'EEG et agissant sur le cœur |
| Alignement contrastif cerveau-cœur (414 sessions, AUC de retrouver la bonne fenêtre) | brut 0,615 ; nettoyé 0,616 ; autre personne 0,503 | Le modèle retrouve la bonne fenêtre du corps dans 61,5 % des cas (hasard : 50 %), et pas chez une autre personne |
| Le même, avec respiration seule | 0,908 | La respiration seule suffit à 0,908 : elle domine la synchronie cerveau-corps |
| Le même, après retrait du muscle et de la respiration | 0,535 [0,531 ; 0,540] : un couplage reste | Sans muscle ni respiration, un petit couplage reste |
| Potentiel évoqué cardiaque contre l'arousal (20 625 essais, 251 personnes) | −0,041 [−0,108 ; +0,027] : aucun effet, ni dans les témoins, ni par région | Le potentiel évoqué cardiaque ne suit pas l'émotion |
| Modèle SDG de Candia-Rivera (40 tests par famille, 20 878 essais, 251 personnes) | aucun test ne résiste à Holm, même dans sa famille | Le modèle de la littérature ne montre rien ici |
| Exposants 1/f du cerveau et du cœur, entre personnes (241 personnes) | β = −0,157 [−0,266 ; −0,037], r = −0,15 | Les personnes au spectre cérébral plus raide ont un spectre cardiaque un peu plus plat |
| Les mêmes, d'un jour à l'autre | +0,050 [−0,108 ; +0,226] | Ce lien n'est pas stable d'un jour à l'autre : fragile |
| Les mêmes, par blocs de 3 min, et leur lien avec l'arousal | interaction +0,010 [−0,030 ; +0,051] | Les deux pentes ne se rapprochent pas plus quand l'émotion est intense |

À retenir :
- Le cerveau prédit un peu le cœur, au-delà de la vidéo, mais l'essentiel passe par le muscle.
- Le HEP et le modèle SDG ne montrent rien.

**Le co-mouvement cerveau-cœur porte-t-il la part de la personne ?** (`analysis/coupling_personal.py`,
règle écrite avant le calcul le 25/11). Essais de H3 (13 940, 229 personnes). Par personne : exposant e et
variation cardiaque h en z ; co-mouvement e×h. Coefficient de e×h sur la part personnelle, en points de note :

| Modèle | Part personnelle | Part du clip |
|---|---|---|
| A : e, h, e×h | −0,007 [−0,058 ; +0,045] | −0,004 [−0,046 ; +0,036] |
| B : A + muscle et muscle×h | −0,002 [−0,054 ; +0,049] | −0,005 [−0,050 ; +0,037] |

**Verdict : non montré.** Les essais où cerveau et cœur bougent ensemble n'ont pas une part personnelle plus
haute. Le seul lien personnel du projet (H3) ne lit donc pas la part personnelle de l'arousal. Limite,
écrite avant : l'exposant par essai est bruité (fidélité ≈ 0,24), un nul ici est une preuve faible.

**Test d'équivalence** (`analysis/coupling_equivalence.py`, règle écrite avant le calcul le 25/11). Borne :
r = 0,058, ce que le modèle livré lit de la part personnelle (`components.py`, 24/11). Pente standardisée
de e×h, intervalle à 90 % : A −0,004 [−0,029 ; +0,020] ; B −0,001 [−0,027 ; +0,023].

**Verdict : remplie.** Le co-mouvement porte moins de la part personnelle que le modèle n'en lit ; s'il
existe, son effet est sous 0,03. Limites : la borne a été fixée après avoir vu les intervalles du test
précédent (mais c'est un chiffre du 24/11) ; elle vaut pour le co-mouvement mesuré par essai, bruité.

## 7. Prédire l'arousal noté de personnes jamais vues (exploratoire)

Exactitude équilibrée (0,5 = hasard), régression logistique, plis faits de personnes et de vidéos
entières, nul par permutation.

| Signaux | Exactitude équilibrée | AUC | Interprétation |
|---|---|---| --- |
| Cœur et peau | 0,527 [0,516 ; 0,536] | 0,536 | Le meilleur signal seul fait à peine mieux que pile ou face |
| Tout le corps | 0,524 [0,515 ; 0,534] | 0,534 | Le corps entier n'apporte pas plus que le cœur et la peau |
| Yeux | 0,508 [0,499 ; 0,516] | 0,509 | Les yeux ne prédisent rien |
| Exposant et offset | 0,506 [0,497 ; 0,515] | 0,508 | L'exposant seul ne prédit rien chez une personne inconnue |
| Puissance par bande | 0,519 [0,511 ; 0,527] | 0,524 | Les bandes de fréquence classiques, presque rien |
| Tout l'EEG | 0,519 [0,510 ; 0,529] | 0,523 | Tout l'EEG, presque rien |
| Tous les signaux | 0,535 [0,525 ; 0,545] | 0,548 | Tout réunir aide à peine : on atteint le plafond de ces signaux |
| **Connaître la vidéo seulement** | **0,697 [0,683 ; 0,710]** | **0,770** | Savoir quelle vidéo a été vue fait bien mieux que tous les capteurs : l'intensité est en grande partie fixée par la vidéo |

- Un protocole négligent (plis mêlant les personnes, sans grouper) gonfle l'EEG de 0,519 à 0,543, et
  « tous les signaux » de 0,535 à 0,544.
- Aucun test de prédiction ne résiste à la correction de Holm.

## 8. Le modèle multimodal et le modèle livré (exploratoire)

Exactitude équilibrée sur les mêmes 10 247 essais (215 personnes), plis de personnes entières ; deux
valeurs séparées par « / » : graines 1 à 5, puis graines 6 à 10. Le détail des 44 premiers changements testés,
chacun avec sa règle écrite avant le calcul, est dans `analysis/archive/journal/RESULTATS_MODELE_DETAIL.md` ; leur
code dans `analysis/archive/analysis/stack_variants.py`.

### 8.1 Comment le modèle livré s'est construit

| Étape | Date | Exactitude équilibrée | Pourquoi livrée |
|---|---|---|---|
| Multimodal (cerveau, cœur, respiration, peau) | 12/11 | 0,536 [0,526 ; 0,546] | |
| Deux signaux (cœur et peau) : le repli | 13/11 | 0,526 [0,516 ; 0,536] | modèle de secours |
| Alignement sur plus d'enregistrements, moyenne de cinq graines | 13/11 | 0,554 | règle remplie (+0,012 puis +0,009) |
| Moyenne avec la régression sur les mesures, ordre des notes | 14/11 | 0,559 [0,549 ; 0,569] | décision de l'équipe |
| Modèle combiné : quatre modèles de nature différente, dont le corps lu par des encodeurs pré-entraînés, puis recentrage par séance | 19/11 | 0,561 [0,550 ; 0,571] | règle remplie sur les deux séries (+0,008 et +0,010) |
| Essais pondérés, place dans la séance, recentrage réduit, lissage entre voisins, résumé pic-fin | 20-22/11 | 0,568 / 0,571 | décisions de l'auteur, aucune règle remplie |
| Cinquième membre JEPA | 24/11 | écart +0,001 / +0,000 | décision de l'auteur |
| Sans les données des yeux, quatre membres | 25/11 | 0,570 / 0,572 | demande des organisateurs |
| Cinq membres, sans les yeux | 25/11 | 0,567 / 0,565 | sans les yeux, le JEPA fait baisser le score : −0,003 [−0,008 ; +0,002] / −0,007 [−0,012 ; −0,002] |
| **Livré : le JEPA lit le corps 6 s après le cerveau, C de la fusion choisi** | 27/11 | **0,571 / 0,569** (C à 1) | décisions de l'auteur, aucune règle remplie (8.2, tests 45 à 53) |

Pris seuls : le cerveau (encodeur appris) fait 0,518, le corps 0,534, les mesures par essai 0,539. Le corps
porte l'essentiel de ce qui est prévisible.

### 8.2 Les 53 changements testés

Trois remplissent leur règle : l'alignement sur plus d'enregistrements (+0,012 [+0,001 ; +0,023]), la
moyenne de cinq graines (+0,009 [+0,004 ; +0,014]) et le modèle combiné. Le corps pré-entraîné seul l'a
remplie une fois contre une référence changée après coup, mais pas sur cinq nouvelles graines
(+0,009 [−0,002 ; +0,020]). Les autres :

| Famille | Changements | Résultat |
|---|---|---|
| Encodeurs et pré-entraînement | encodeurs entraînés avec les notes, puissance par électrode, jeux externes (BBBD, Pavlov et al. 2022), alignement plus long ou entre personnes, objectif par modalité, modalité abandonnée, corps décalé de 2 s, HuBERT-ECG figé ou réentraîné, Mantis, LoRA, faux négatifs retirés, négatifs entre sessions, perte sigmoïde, montée puis cosinus, alignement transductif, fenêtres décalées | aucun gain confirmé (écarts de −0,009 à +0,011) |
| Combinaison des modèles | poids appris, moyenne des logits, ordre des notes dans le modèle combiné, dix graines au lieu de cinq | rien (de −0,004 à +0,001) |
| Mesures en plus | réponse rapide de la peau, changement après la vidéo, phase respiratoire et cardiaque au début | rien ; la phase fait baisser (−0,004 / −0,006 [−0,011 ; −0,001]) |
| Séance et voisins | entrées centrées par séance, centrage partiel, recentrage partiel des probabilités, contraste avec l'essai précédent | rien ; centrer les entrées par séance fait perdre (−0,005 / −0,005) |
| Apprentissage | valence et dominance en appoint, essais notés de l'exploration, participants qui se ressemblent, auto-apprentissage, sens fixés par la littérature | rien (de −0,005 à +0,002) |
| JEPA | membre à part (40 puis 160 époques), mêlé à l'alignement contrastif | rien ; seul, le membre JEPA reste sous l'alignement contrastif |
| JEPA, 27/11 (tests 45 à 49) | corps lu 2, 4, 5, 6 ou 8 s après le cerveau ; régulariseurs VICReg et SIGReg ; un délai par modalité (retiré avant tout résultat) | rien ; à 6 s, le membre JEPA gagne +0,007 / +0,008 mais le modèle non : cinq moins quatre +0,001 [−0,005 ; +0,007] / −0,003 [−0,008 ; +0,002] ; livré par décision |
| Fusion, 27/11 (tests 50 à 52) | corps lu 6 s plus tard ; C de la régression choisi par validation interne ; régression sans le cerveau | rien : 6 s +0,003 / −0,002 ; C choisi +0,002 [−0,000 ; +0,004] / −0,001 [−0,003 ; +0,001], livré par décision ; sans le cerveau −0,006 / **−0,009 [−0,017 ; −0,002]** : le cerveau aide dans la fusion |
| Membres, 27/11 (test 53) | chaque membre retiré à tour de rôle (intervalles à 99 %) | aucun utile ni nuisible démontré ; le corps aide le plus (+0,006 / +0,007), logistique et boosting légèrement négatifs, chacun redondant avec l'autre |

### 8.3 Ce que ces tests apprennent

- **Le hasard de l'entraînement** : relancées sur la carte graphique avec les mêmes graines, les mêmes
  modèles bougent d'environ 0,4 point, plus que la plupart des écarts testés. D'où la règle des deux séries
  de graines indépendantes.
- **La vidéo comme repère, jamais comme entrée** : la note moyenne de la vidéo chez les autres participants
  fait 0,697 ; avec tous les signaux en plus, 0,696. Les signaux n'ajoutent rien à ce que la vidéo dit déjà.
- **Un seul test sur les participants d'exploration** (14/11) : 0,543 [0,521 ; 0,566] pour le modèle livré
  au 13/11 ; les trois changements du 14/11 réunis, écart −0,005 [−0,022 ; +0,012].

### 8.4 Ce que le modèle lit

Les trois analyses ci-dessous ont leur règle écrite avant le calcul (23-24/11) ; elles ont été relancées
sans les données des yeux le 25/11 (`analysis/reproduce/model_findings.py`), sans changer de verdict.

**La lisibilité du corps est-elle un trait de la personne ?** (`analysis/readability.py`). La lisibilité
d'une séance est la corrélation de Spearman, entre ses essais notés, de la probabilité hors-pli et de la
note. 57 participants ont une séance valide les deux jours : corrélation jour 1 / jour 2 de −0,18
[−0,42 ; +0,07] (−0,13 avec les yeux) ; la plus petite corrélation détectable est 0,33. Réplication sur 17
participants d'exploration : +0,44 [−0,07 ; +0,80]. **La règle n'est pas remplie** : rien n'indique un
trait stable, et une stabilité modeste ne peut être ni montrée ni exclue.

**Le plafond du score** (`analysis/ceiling.py`). Les notes de deux vidéos sœurs (même thème) corrèlent à
0,58 le même jour et 0,53 des jours différents : environ la moitié de la variance d'une note est fiable. Un
prédicteur parfait de cette part atteindrait environ 0,75 [0,73 ; 0,76]. La note moyenne de la vidéo
explique 34 % de la variance des notes centrées ; le modèle du corps, 4 %.

**Le corps lit-il le contenu ou la personne ?** (`analysis/components.py`). La note centrée est découpée en
une part partagée (la note moyenne de la vidéo chez les autres participants) et une part personnelle
(l'écart à ce consensus) ; la vidéo ne sert qu'à ce découpage après coup.

| | Part partagée | Part personnelle | Écart |
|---|---|---|---|
| Graines 1 à 5 | 0,26 [0,24 ; 0,28] | 0,06 [0,04 ; 0,08] | +0,20 [+0,17 ; +0,23] |
| Graines 6 à 10 | 0,25 [0,23 ; 0,28] | 0,07 [0,05 ; 0,09] | +0,19 [+0,16 ; +0,22] |

**Verdict : le corps suit surtout la part partagée**, ce que la vidéo fait ressentir à tous. Limite : cette
part peut aussi refléter la luminosité et le son des vidéos, auxquels le cœur répond sans émotion.

**Combien de corps pour noter une vidéo ?** (`analysis/crowd.py`, règle écrite avant le calcul le 25/11).
On moyenne la probabilité du modèle sur N spectateurs d'une vidéo, et on la compare à la note moyenne des
autres spectateurs. 109 vidéos ont au moins 40 spectateurs ; 500 tirages des foules et des vidéos.

| N spectateurs | 1 | 5 | 10 | 20 | 30 |
|---|---|---|---|---|---|
| Corps, graines 1 à 5 | 0,24 [0,05 ; 0,43] | 0,44 | 0,51 | 0,56 [0,45 ; 0,66] | 0,57 |
| Corps, graines 6 à 10 | 0,24 [0,04 ; 0,42] | 0,44 | 0,51 | 0,56 [0,44 ; 0,66] | 0,57 |
| Notes humaines (référence) | 0,56 | 0,82 | 0,89 | 0,92 | 0,92 |

**Verdict : les deux règles sont remplies.** Une foule de 20 corps note la vidéo (r = 0,56), bien mieux
qu'un seul (gain +0,32 [+0,15 ; +0,52], les deux séries de graines). 90 % du plateau est atteint vers
15 spectateurs ; il faut 20 à 30 corps pour valoir une seule note humaine. Limites, écrites avant : le
modèle a été entraîné sur d'autres spectateurs des mêmes vidéos, donc le résultat vaut pour ces vidéos,
pas pour des vidéos jamais vues ; une part peut venir de la lumière et du son.

**Comparaison avec l'état de l'art** (recherche ciblée). En laissant chaque sujet de côté, l'arousal se
prédit entre 0,52 et 0,57 sur DEAP et entre 0,56 et 0,60 sur AMIGOS (revue de 2025, arXiv 2505.18175) :
notre score est dans cette norme. Aucune étude trouvée ne teste la stabilité de la lisibilité d'un jour à
l'autre. Le plafond est une forme du plafond de bruit des neurosciences (Lage-Castellanos et al. 2019) ;
les vidéos sœurs n'étant pas la même vidéo, 0,75 est sans doute une borne basse.

**La part de la vidéo et la part de la personne, une seule méthode** (25/11, descriptif, écrit avant le
calcul dans `analysis/reproduce/two_parts.py`). Une même fonction découpe les notes partout
(`clip_part`, `stimulus/targets.py`) ; ses deux définitions, la moyenne de la vidéo chez les participants
d'exploration (Q3 du module stimulus) ou chez les autres participants de confirmation (`components.py`),
corrèlent à 0,96 sur 10 247 essais. Q3, relancée telle qu'enregistrée, redonne les pentes du module
stimulus à la troisième décimale. Passée par la même régression, la probabilité du modèle suit la part de
la vidéo (+0,19 [+0,15 ; +0,23] écart-type par point de note) cinq fois plus que la part de la personne
(+0,04 [+0,02 ; +0,05]) ; aucun signal ne suit la part de la personne.

Sources des encodeurs externes : HuBERT-ECG (Coppola et al. 2024, doi:10.1101/2024.11.14.24317328 ; poids
`Edoardo-BS/hubert-ecg-base`, CC BY-NC 4.0) ; Mantis (Feofanov et al. 2025, arXiv:2502.15637 ; poids
`paris-noah/Mantis-8M`, Apache-2.0).

## 9. Combien de tests, et lesquels résistent

| | Tests | p < 0,05 | Holm dans la famille | Holm sur tous | Interprétation |
|---|---|---|---|---| --- |
| Confirmatoires | 10 | 8 | (sans correction, prévu ainsi) | | Les hypothèses écrites à l'avance : 8 tests sur 10 significatifs |
| Exploratoires (43 familles) | 371 | 174 | 82 | 26 | Sur 371 tests, environ 19 sortiraient par hasard ; les 26 qui résistent à la correction la plus stricte sont les résultats à croire |

Les 26 tests qui résistent à Holm sur tous les tests exploratoires portent sur trois choses :
1. H3 et ses contrôles (respiration, oscillations, yeux, fuite cardiaque, jour) ;
2. le gain de l'exposant au-delà des signaux du corps pour l'arousal, au total et par région ;
3. la conductance et la fréquence respiratoire au niveau des vidéos.

Aucun contrôle de H1 ne résiste à Holm sur tous les tests, mais la plupart résistent dans leur famille.
Les variantes du modèle multimodal (section 8) ne sont pas dans ce compte, ni les analyses jugées par une
règle d'intervalle sur deux séries de graines ou par bootstrap, sans p-valeur (`components.py`,
`readability.py`, `crowd.py`, `coupling_personal.py`, `coupling_equivalence.py`).

## 10. En une phrase par résultat

- **H1** : l'exposant EEG monte un peu avec l'arousal noté, dans chaque personne. L'effet est petit, tient
  avec les contrôles, mais ne se retrouve pas dans FACED.
- **H1b** : il n'est pas plus fort que l'effet de la valence.
- **H2** : il survit au contrôle de l'artefact cardiaque.
- **H3** : l'exposant et la fréquence cardiaque covarient au-delà de la vidéo. C'est le résultat le plus
  solide, mais il n'existe pas au niveau des vidéos. La prédiction d'un organe par l'autre (section 6), elle,
  passe surtout par le muscle.
- **Prédiction** : l'arousal noté de personnes jamais vues se prédit à peine (0,53 à 0,57 d'exactitude
  équilibrée), loin de ce que donne l'identité de la vidéo (0,70).

**Sans les données des yeux** (25/11). Les organisateurs ont annoncé que le regard et la pupille ne sont
alignés ni avec les autres signaux ni avec les horodatages des vidéos, et demandent de ne pas les utiliser.
Cinq mesures sont retirées de tous les modèles (`pupil`, `blink_n_video`, `sacc_n_video`, `sacc_amp_video`,
`gaze_disp_video`) ; les essais évalués restent les mêmes, pour comparer. Les nouveaux chiffres sont dans
la section 8 ; les résultats écrits avant cette date qui utilisaient la pupille ou le regard (sections 4,
5 et 7) sont à lire avec cette réserve.

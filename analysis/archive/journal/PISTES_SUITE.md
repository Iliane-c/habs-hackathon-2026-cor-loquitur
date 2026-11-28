# Après H1-H3 : respiration, multimodal et décodage d'abord

Écrit le 11 novembre 2026, mis à jour le 15 novembre. Ce document ne contient aucun résultat : ils sont dans les fichiers de `out/confirmation/`, jamais commités. Tout ce qui suit le lancement unique de confirmation (11/11) est exploratoire.

## 1. Synthèse

**État au 15 novembre.** Les trois pistes prioritaires (respiration, apport de l'EEG au-delà du corps, décodage sans fuite) sont faites, ainsi que le potentiel évoqué cardiaque (piste 7). La piste 5 a été traitée autrement (couplage dans les deux sens, modèle SDG). Les pistes 4 et 6 ne sont pas faites. Depuis, le travail s'est surtout porté sur la prédiction de l'arousal noté et sur un modèle multimodal livrable, avec de nombreuses variantes testées une à une (section 2 bis).

**Ce qui manque le plus : le socle de robustesse de la section 3.** Le décompte des tests et la correction de Holm sont faits, mais ni le plus petit effet d'intérêt, ni le test d'équivalence, ni la courbe de spécification, ni l'injection d'un effet connu. Le document du 11/11 le jugeait non optionnel et à faire avant les pistes 4 à 7.

Il reste 15 jours calendaires jusqu'au 30 novembre 2026, rédaction comprise. Proposition : 2 à 3 jours pour le socle de robustesse, puis la figure 3, l'article et la présentation ; abandonner les pistes 4 et 6.

**Contrainte commune.** La fidélité intra-essai de l'exposant (moitié contre moitié) vaut environ 0,24 après correction EMG. Par Spearman-Brown, l'essai entier atteint environ 0,39 (calcul de ce travail). Toute corrélation par essai sera donc fortement atténuée. Toute estimation sur une sous-fenêtre d'essai sera encore plus bruitée. Une vidéo de 10 s contient environ 13 battements.

| Rang | Piste | Valeur pour le jury* | Coût prévu (jours) | État au 15/11 | Où |
|---|---|---|---|---|---|
| 1 | Respiration comme confondant de H1-H3 | 3,95 | 3 | Faite | `analysis/respiration.py` |
| 2 | Modèle multimodal intra-personne | 4,40 | 5 | Faite, puis prolongée (section 2 bis) | `analysis/multimodal.py` |
| 3 | Décodage sans fuite : bande, apériodique, périphérique | 4,10 | 3 | Faite | `analysis/decode.py` |
| 4 | Dynamique dans l'essai : début, plateau, fin | 3,65 | 2 | Non faite (seule la forme de la réponse cardiaque l'est) | `analysis/archive/analysis/heart_shape.py` |
| 5 | Modèle décalé entre essais cerveau-cœur | 3,40 | 2 | Faite autrement : couplage dans les deux sens, modèle SDG, test placebo sur les essais voisins | `analysis/archive/analysis/coupling.py`, `analysis/archive/analysis/sdg.py`, `analysis/archive/analysis/checks.py` |
| 6 | DFA alpha1 regroupé, validé par simulation | 2,75 | 4 | Non faite ; remplacée par l'exposant 1/f du cœur par session, jour et bloc de 3 min | `analysis/archive/analysis/exponents.py` |
| 7 | Potentiel évoqué cardiaque (HEP) par arousal | 2,65 | 4 | Faite | `extraction/hep.py`, `analysis/archive/analysis/hep.py` |

\*Notation de ce travail, sur 5 : méthode et preuve 35 %, apport 25 %, reproductibilité 25 %, question 15 %. Le rang pondère cette valeur par le coût. La piste 1 passe devant la 2 car elle protège directement le résultat confirmatoire pour un coût moindre.

## 2. Les pistes

### Piste 1. La respiration peut produire ou masquer l'effet d'arousal

**État au 15/11.** Faite (`analysis/respiration.py`, sortie `respiration.json`) à partir des mesures périphériques par essai de `extraction/peripheral.py`.

**Ce qu'elle montrerait.** Si l'effet de l'arousal sur l'exposant, et le couplage exposant-cœur, survivent à un contrôle de la respiration. L'exposant EEG est verrouillé en phase sur le cycle respiratoire, dans 53 des 62 canaux EEG au repos, et la modulation grandit avec la respiration profonde ([Kluger et al. 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10404236/)). La fréquence et le volume respiratoires modifient aussi l'arythmie sinusale, donc la fréquence cardiaque, sans changement vagal ([Grossman et al. 2006](https://pubmed.ncbi.nlm.nih.gov/16868273/)). Une émotion qui change la respiration crée donc un chemin commun vers le cerveau et le cœur.

**Méthode.** Par essai, extraire la fréquence respiratoire, l'amplitude de la ceinture (proxy du volume) et la part de la fenêtre passée en inspiration. Les ajouter en covariables, centrées par personne, au modèle confirmatoire. Proposition de ce travail : une médiation statistique arousal → respiration → exposant. La note étant donnée après la vidéo, l'ordre causal est faible. La version complète de Kluger (exposant résolu en temps, régression de la phase) est hors budget.

**Données et code.** Signal de ceinture, détection des cycles, un script d'extraction par session.

**Coût.** 3 jours, dont 1 à 2 pour l'extraction.

**Risques.** Avec 2 à 3 respirations par essai, la part d'inspiration varie surtout au hasard. Elle ajoute du bruit plus qu'un biais, sauf si l'apparition de la vidéo provoque une inspiration réflexe.

**Lecture.** H1 positive et stable : l'effet n'est pas un sous-produit respiratoire. H1 positive mais atténuée : rapporter la part médiée, sans conclure à une cause. H1 nulle : ajouter des covariables pour « faire apparaître » un effet est une analyse exploratoire, à étiqueter comme telle.

### Piste 2. L'EEG apporte-t-il quelque chose au-delà de la pupille et de la conductance ?

**État au 15/11.** Faite (`analysis/multimodal.py`), avec la pupille, la conductance, le cœur et la respiration extraits pour les 418 sessions. Prolongée par le modèle multimodal appris (section 2 bis).

**Ce qu'elle montrerait.** Si l'exposant EEG porte une information d'arousal absente des marqueurs périphériques, ou s'il n'en est qu'une lecture. Aucune étude trouvée ne confronte essai par essai l'exposant à ces marqueurs. En images de 6 s, pupille et conductance suivent l'arousal quelle que soit la valence, alors que la décélération cardiaque suit surtout la valence (−1,76 bpm pour le déplaisant, −0,81 pour le neutre) ([Bradley et al. 2008](https://pmc.ncbi.nlm.nih.gov/articles/PMC3612940/)).

**Méthode.** Par essai : pupille de 2 s à la fin de la vidéo moins la ligne de base, car le réflexe lumineux occupe 0,6-1,6 s ; amplitude phasique EDA à 1-4 s (décomposition CDA ou cvxEDA) ; fréquence cardiaque précoce et tardive (déjà en colonnes) ; respiration (piste 1) ; exposant. Modèle mixte : `note_arousal ~ signaux centrés par personne + (signaux | participant) + (1 | vidéo)`. Comparer la variance propre de chaque signal, et tester le gain de l'exposant au-delà de pupille et EDA. Ce modèle est une proposition de ce travail, fondée sur les latences de Bradley.

**Données et code.** Extraction pupille (interpolation des clignements) et EDA, qui n'existent pas encore. C'est l'investissement le plus lourd, mais il nourrit aussi les pistes 3 et la section 3.

**Coût.** 5 jours.

**Risques.** Les fichiers vidéo ne sont pas publiés, donc la luminance ne peut pas être régressée. L'effet aléatoire vidéo n'en absorbe qu'une partie, car chaque vidéo est vue par beaucoup de participants. Dans une étude de pupille, 39 % des essais ont été rejetés pour plus de 50 % d'interpolation ([étude pupille et récit](https://pmc.ncbi.nlm.nih.gov/articles/PMC7993253/)). Certains participants ne répondent pas en EDA.

**Lecture.** Si H1 est positive, la piste dit si l'effet est propre au cortex ou redondant avec l'éveil autonome. Si H1 est nulle mais que pupille et EDA suivent la note, l'arousal noté est bien mesurable dans ces données : le nul de l'EEG devient informatif.

### Piste 3. Décoder l'arousal sans fuite comble un vide de la littérature

**État au 15/11.** Faite (`analysis/decode.py`) : plis faits de personnes entières, nul par permutation, et mesure de ce qu'un protocole négligent gonfle.

**Ce qu'elle montrerait.** Si l'exposant ajoute à la puissance de bande pour prédire l'arousal. Aucune comparaison directe apériodique contre bande pour l'arousal n'a été trouvée. Le seul travail apériodique-arousal sur DEAP ne décode pas ([Borah et al. 2024](https://www.biorxiv.org/content/10.1101/2024.03.11.584477v1)). La littérature DEAP est minée par la fuite : 87 % de 101 articles ont au moins un défaut, avec une précision gonflée jusqu'à 46 points ([Khan et al. 2025](https://arxiv.org/abs/2508.02417)).

**Méthode.** Même classifieur linéaire à régularisation fixe sur quatre jeux : (a) puissance de bande, (b) exposant et offset, (c) les deux, (d) bande corrigée de l'apériodique. Ajouter un bras périphérique (piste 2) comme référence. Trois validations côte à côte : intra-personne par essais groupés, sujet laissé dehors, puis sujet et vidéo laissés dehors ensemble ([partition par stimulus](https://bcmi.sjtu.edu.cn/~blu/papers/2021/2021-18.pdf)). Prétraitement et standardisation dans les plis d'entraînement. Rapporter l'AUC contre un nul par permutation et la distribution par personne.

**Données et code.** Colonnes existantes ; scikit-learn avec `GroupKFold`.

**Coût.** 3 jours.

**Risques.** L'exposant et l'offset identifient les sujets sur DEAP ([arXiv 2503.13465](https://arxiv.org/pdf/2503.13465)). Une validation non groupée gonfle donc surtout les traits apériodiques. Grouper par personne, pas par identifiant, car une personne peut en porter plusieurs. La fidélité de 0,39 plafonne la précision.

**Lecture.** La chute entre validation intra-personne et validation sujet-vidéo mesure la part d'identité dans le « décodage ». Un apériodique au hasard alors que le bras périphérique décode, avec les mêmes plis, est une preuve d'absence et non un échec de détection.

### Piste 4. Séparer début, plateau et fin de la vidéo

**État au 15/11.** Non faite pour l'exposant. Seule la forme de la réponse cardiaque (début et fin de la vidéo) est calculée (`analysis/archive/analysis/heart_shape.py`). Proposition : l'abandonner faute de temps.

**Ce qu'elle montrerait.** Si l'effet d'arousal change de sens au cours des 10 s. En images, l'exposant devient d'abord plus raide puis plus plat, dans un schéma biphasique ([Kałamała et al. 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC12235562/)). Un stimulus fait tourner le spectre même après retrait du potentiel évoqué ([Gyurkovics et al. 2022](https://www.jneurosci.org/content/42/37/7144)). Aucune étude trouvée ne suit l'exposant dans une vidéo émotionnelle.

**Méthode.** Les colonnes par fenêtre existent déjà. Exclure la première seconde, contaminée par la réponse évoquée. Tester l'interaction arousal × fenêtre. Pour un décours fin, appliquer la version événementielle de SPRiNT (fenêtres de 500 ms) sur des spectres moyennés par tercile d'arousal, comme [Rawls et Sponheim 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12134716/), dont le code est ouvert.

**Coût.** 2 jours, 4 avec SPRiNT par condition.

**Risques.** Les sous-fenêtres par essai sont très bruitées ; seule l'analyse par condition est crédible pour le décours fin. Multiplier les fenêtres multiplie les tests.

**Lecture.** Un effet confiné à la fin s'accorde avec une note qui reflète surtout la fin du clip. Un H1 nul sur l'essai entier peut masquer deux phases opposées : hypothèse exploratoire, pas un sauvetage.

### Piste 5. Un modèle décalé entre essais pour la direction cerveau-cœur

**État au 15/11.** Traitée autrement. `analysis/archive/analysis/coupling.py` teste si chaque organe prédit l'autre chez des personnes jamais vues, dans la même fenêtre, avec et sans le muscle. `analysis/archive/analysis/sdg.py` applique le modèle SDG de Candia-Rivera sur les séries continues, avec un témoin décalé d'au moins 60 s. `analysis/archive/analysis/checks.py` teste la note des essais voisins (placebo). Le modèle croisé décalé entre essais n'a pas été fait.

**Ce qu'elle montrerait.** Si l'exposant d'un essai prédit la fréquence cardiaque du suivant mieux que l'inverse. Le modèle DiCa-BHI rapporte une causalité cœur → EEG apériodique renforcée sous émotion ([Catrambone et al. 2026](https://pubmed.ncbi.nlm.nih.gov/42636116/), [DOI](https://doi.org/10.1109/tbme.2026.3727058)), mais aucun code n'a été trouvé.

**Méthode.** Proposition de ce travail : modèle mixte croisé décalé sur la série des essais, avec la colonne d'écart aux essais voisins comme modérateur. Option : PySDG sur la session continue ([dépôt](https://github.com/dtu-digital-health/pysdg)), qui prend l'EEG et les temps de battements.

**Coût.** 2 jours ; plus 4 avec PySDG.

**Risques.** SDG a été appliqué sur des fenêtres de 15 s, et l'étude d'arousal qui l'utilise ne trouve pas le couplage alpha-HF prévu ([Fourcade et al. 2024](https://www.biorxiv.org/content/10.1101/2024.01.04.574165v1.full)). Une précédence statistique n'est pas une cause.

**Lecture.** Une asymétrie cohérente avec Catrambone constitue une réplication conceptuelle. Si H3 est nulle, ce modèle n'a pas de couplage à orienter : le garder en annexe.

### Piste 6. DFA alpha1 regroupé par tercile, seulement après simulation

**État au 15/11.** Non faite. `analysis/archive/analysis/exponents.py` mesure à la place l'exposant 1/f du cœur sur des séries continues (session, jour à jour, blocs de 3 min), ce qui évite les jonctions entre essais. Proposition : l'abandonner.

**Ce qu'elle montrerait.** Si la structure à court terme des intervalles RR change avec l'arousal. Aucun article ne valide alpha1 sur des segments concaténés de moins de 20 battements. La méthode transposable compte les motifs seulement à l'intérieur des segments ([Grandy et al. 2016](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4810375/)).

**Méthode.** Proposition de ce travail : boîtes de 4 à 12 battements qui ne traversent pas d'essai, variances moyennées par tercile d'arousal, réponse cardiaque évoquée soustraite. Valider d'abord sur des séries synthétiques à alpha connu, découpées en segments de 13 battements, et comparer à des surrogats. Au niveau session, alpha1 et alpha2 sur la série continue.

**Coût.** 4 jours.

**Risques.** Les jonctions créent de fausses corrélations ([PLoS One 2017](https://journals.plos.org/plosone/article?id=10.1371%2Fjournal.pone.0174144)). Alpha1 aux petites échelles dépend des grandes échelles ([PMC8775092](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8775092/)). La respiration modifie aussi la structure RR.

**Lecture.** Quel que soit H1-H3, un résultat ici ne vaut que si la simulation montre un biais faible. Sinon, rapporter la simulation seule comme résultat méthodologique.

### Piste 7. Le potentiel évoqué cardiaque, en dernier

**État au 15/11.** Faite, extraite pour les 418 sessions (`extraction/hep.py`) et analysée (`analysis/archive/analysis/hep.py`) avec des battements tirés au hasard, l'onde T de l'ECG et la fréquence cardiaque comme témoins.

**Ce qu'elle montrerait.** Une lecture du lien cerveau-cœur à l'échelle du battement. Sous arousal élevé, un cluster fronto-central à 328-360 ms est plus négatif ([Fourcade et al. 2024](https://www.biorxiv.org/content/10.1101/2024.01.04.574165v1.full)).

**Méthode.** Époques verrouillées sur l'onde R, moyennées par tercile, avec des pics R surrogats comme contrôle.

**Coût.** 4 jours.

**Risques.** Piège propre au projet, inférence de ce travail : la soustraction d'un gabarit cardiaque retire la moyenne verrouillée sur le battement, donc une partie du HEP lui-même. Il faut repartir de l'EEG non nettoyé. Or aucun consensus n'existe pour retirer l'artefact de champ cardiaque, et les paramètres d'époque changent les valeurs ([Virjee et al.](https://www.biorxiv.org/content/10.1101/2024.07.23.604405.full)).

**Lecture.** Indépendante de H1-H3 ; utile seulement si les pistes 1 à 4 sont finies.

## 2 bis. Ce qui s'est ajouté depuis le 11 novembre

Toutes exploratoires, chacune avec sa règle écrite dans l'en-tête du script avant le lancement. Le détail
est dans `docs/journal/TRAVAIL_EN_COURS.md` (sections 5 et 5 bis).

| Travail | État au 15/11 | Où |
|---|---|---|
| Réplication de H1 sur FACED (Chen et al. 2023, *Scientific Data* 10, 740, doi:10.1038/s41597-023-02650-w ; Synapse syn50614194 ; copie BIDS NEMAR nm000112, CC-BY-4.0) | Lancée une seule fois le 12/11 | `analysis/faced.py` |
| Inventaire de tous les tests, corrections de Holm, erreurs de type S et M | Fait, à relancer après tout nouveau test | `analysis/multiplicity.py` |
| Explications concurrentes de H1 et H3 (artefact cardiaque, forme de l'effet, stabilité) ; ligne de base, clignements, lien au niveau des vidéos | Faites | `analysis/archive/analysis/counter.py`, `analysis/archive/analysis/checks.py`, `analysis/extras.py`, `analysis/levels.py` |
| Couplage des exposants 1/f de l'EEG et du cœur | Fait | `analysis/archive/analysis/exponents.py` |
| Alignement contrastif du cerveau et du cœur, avec ses contrôles | Fait | `analysis/align.py` |
| Modèle multimodal de l'arousal (cerveau, cœur, respiration, peau), comparé au modèle à deux signaux | Fait | `analysis/fusion.py` |
| Modèle livrable pour les 29 participants mis à part | Livré le 13/11, modifié le 14/11 (ordre des notes, moyenne avec 24 mesures par essai) | `model/`, `process.py` |
| Trois changements du modèle livré réunis, testés une seule fois sur les participants d'exploration | Fait le 14/11 | `analysis/archive/analysis/holdout.py` |
| Variantes de l'alignement testées une à une sur cinq graines : alignement sur plus d'enregistrements (dont BBBD), plus long, entre personnes, objectif propre à chaque modalité, modalité abandonnée, corps décalé de 2 s | Faites ; le modèle livré n'a pas changé depuis le 14/11 | `analysis/pretrain.py`, `analysis/pretrain_seeds.py`, `analysis/variants.py`, `analysis/longer.py`, `analysis/archive/analysis/intersubject.py` |
| Encodeurs pré-entraînés pour le corps : HuBERT-ECG pour le cœur (figé, puis deux couches réentraînées), Mantis pour la respiration et la peau (figé) | Faits ; le modèle livré n'a pas changé | `analysis/heart_encoder.py`, `analysis/heart_tune.py`, `analysis/body_encoders.py` |
| Les trois encodeurs pré-entraînés du corps, avec leurs deux dernières couches réentraînées, puis avec des adaptateurs LoRA | Faits le 16/11 ; le modèle livré n'a pas changé | `analysis/body_tune.py`, `analysis/lora.py` |
| Fenêtres qui se recouvrent retirées des négatifs, choisi dans une boucle interne | Fait le 16/11 ; le modèle livré n'a pas changé | `analysis/negatives.py` |
| Recette d'optimisation, négatifs entre sessions sauf même vidéo, puis perte sigmoïde, chacun dans la boucle interne | Faits le 17/11 ; le modèle livré n'a pas changé | `analysis/negatives.py` |
| Pavlov et al. 2022 dans l'alignement (boucle interne), recentrage par séance, moyenne de quatre modèles | Faits le 19/11 ; aucun ne remplit la règle, le modèle livré n'a pas changé | `analysis/negatives.py --change external`, `analysis/stack.py` |
| Candidat combiné (corps pré-entraîné + négatifs entre sessions, moyenne de quatre, recentrage par séance) | Fait le 19/11 ; règle remplie sur les graines 1 à 5 et 6 à 10 | `analysis/stack.py --session-shift` |

**À lire avec prudence.** Les variantes de l'alignement ont été testées sur les mêmes essais : treize avec
les quatre suivants et Pavlov, choisis dans une boucle interne, puis la moyenne de quatre modèles. Chaque nouvel essai affaiblit la lecture des précédents ; un écart proche du seuil peut
venir du hasard. Proposition : arrêter là les variantes de l'alignement.

Sources des encodeurs, à citer à chaque usage : HuBERT-ECG, Coppola et al. 2024, medRxiv,
doi:10.1101/2024.11.14.24317328, poids `Edoardo-BS/hubert-ecg-base` (CC BY-NC 4.0) ; Mantis, Feofanov et
al. 2025, arXiv:2502.15637, poids `paris-noah/Mantis-8M` (Apache-2.0) ; BBBD, Madsen, Kuppa, Parra 2025,
bioRxiv, doi:10.1101/2025.04.29.651259, Zenodo doi:10.5281/zenodo.19241964 (CC-BY-4.0). Aucun poids ni
aucune donnée externe n'est dans le dépôt.

## 3. Robustesse et rapport

**Le socle de robustesse transforme un résultat, positif ou nul, en preuve.** Il coûte 2 à 3 jours et passe avant les pistes 4 à 7.

**État au 15/11.**

| Élément | État |
|---|---|
| Plus petit effet d'intérêt, fixé avant d'ouvrir les résultats | Non fait. Les résultats sont ouverts depuis le 11/11 : s'il est fixé maintenant, le dire |
| Verdict à trois issues (p, TOST, facteur de Bayes ou ROPE) | Non fait |
| Courbe de spécification | Non faite |
| Contrôle positif physiologique (pupille et conductance contre arousal) | Fait (`analysis/multimodal.py`) |
| Contrôle positif technique (yeux ouverts contre fermés ; effet injecté) | Non fait |
| Séparer confirmatoire et exploratoire | Fait : commit du plan gelé `faa3815`, section 5 bis de `docs/journal/TRAVAIL_EN_COURS.md` |
| Décompte de tous les tests, Holm, erreurs de type S et M (ajouté depuis) | Fait (`analysis/multiplicity.py`) |
| Réplication sur des données indépendantes (ajoutée depuis) | Faite sur FACED (`analysis/faced.py`) |

**Plus petit effet d'intérêt, fixé avant d'ouvrir les résultats.** Ancres proposées : |r| = 0,1 ou dz = 0,2 intra-personne ; pour le décodage, 2 à 3 points d'AUC. Ces ancres viennent de nos notes, pas d'une norme. Committer ce choix avec sa date. S'il est ajouté après le gel du plan confirmatoire, le dire.

**Verdict à trois issues.** Rapporter ensemble p, test d'équivalence TOST contre ± ce seuil ([Lakens et al. 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC6412612)) et facteur de Bayes ou HDI avec ROPE de ±0,1 unité standardisée ([Kruschke 2018](https://www.psychologicalscience.org/journals/ampps/2515245918771304/)). Issue : effet, équivalence à zéro, ou non concluant.

**Courbe de spécification.** Modèle : [Gil Avila et al. 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC11729367), 48 spécifications, facteurs de Bayes par spécification, inférence conjointe contre 500 courbes nulles ; méthode générale dans [Simonsohn et al. 2020](https://www.doi.org/10.1038/s41562-020-0912-z). Dimensions proposées : bande (3-30 Hz confirmatoire, 2-40, 4-40 comme Borah) ; méthode (régression censurée, specparam fixe ou avec coude) ; nettoyage cardiaque oui ou non ; correction EMG oui ou non ; région ; arousal continu ou en terciles ; avec ou sans essais signalés aberrants. Permuter les notes à l'intérieur de chaque sujet pour le nul. Marquer la spécification confirmatoire dans la courbe.

**Contrôles positifs.** Physiologique : pupille et EDA contre arousal (piste 2). Technique : exposant et alpha yeux ouverts contre yeux fermés sur le repos. Proposition de ce travail : injecter un changement d'exposant connu dans de vrais essais et mesurer le taux de récupération. Cela chiffre ce que la fidélité de 0,24 permet de détecter.

**Séparer confirmatoire et exploratoire.** Citer les commits du plan gelé et du sous-ensemble de nettoyage. Toute la section 2 est exploratoire, sauf mention contraire.

## 3 bis. Ce qui reste à faire d'ici le 30 novembre

Par ordre de priorité proposé :

1. ~~Finir le test en cours (`analysis/body_tune.py`)~~ : fait le 16/11. Les variantes de l'alignement
   s'arrêtent là.
2. Le socle de robustesse manquant (section 3) : seuil d'équivalence, TOST, courbe de spécification.
3. La figure 3, l'article et la présentation.
4. Prévenir l'équipe que le modèle livré a changé le 14/11 et que la prédiction dure plus longtemps.
5. Corriger la ligne périmée sur FACED dans la partie 9 de `docs/STATE_OF_THE_ART.md`.
6. Fusionner la branche `confirmation` dans `main`, sur accord de l'équipe.
7. À la fin du projet, supprimer toutes les données locales (HABS, FACED, BBBD, et les dossiers `out/`,
   dont les tracés et les représentations du cœur et les poids des encodeurs).

## 4. Ce qu'il ne faut pas faire

**Les pièges suivants coûtent plus de crédibilité qu'ils ne rapportent.**

| Piège | Pourquoi |
|---|---|
| DFA, pente spectrale RR ou entropie par essai | 13 battements donnent une ou deux bandes de fréquence utiles |
| Mesures fractales de pupille ou EDA sur 10 s | Même sur 70-90 s, la DFA pupillaire ne sépare pas horreur et neutre ([PMC7993253](https://pmc.ncbi.nlm.nih.gov/articles/PMC7993253/)) |
| Indices sympathiques résolus en temps par essai | 15 s nécessaires, 5 s jugées insuffisantes ([Candia-Rivera 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC11732425)) |
| Modèles de fondation EEG | Gains modestes ; EEGNet souvent aussi bon ([EEG-FM-Compass](https://arxiv.org/abs/2601.17883)) |
| Découper un essai entre plis, ou valider sans grouper par personne | Fuite d'identité, voir piste 3 |
| Compter les spécifications significatives | Sans nul par permutation, ce compte ne signifie rien |
| Seuil d'équivalence choisi après les résultats | Circularité |
| Décalage circulaire comme seul surrogat | Jusqu'à 100 % de faux positifs ([Harris, préprint](https://storage.prod.researchhub.com/uploads/papers/2025/11/22/2020_44uWnQ5.11.29.402719v3.full.pdf)) |
| Se présenter comme première étude | Catrambone 2026 étudie déjà l'apériodique cerveau-cœur sous émotion |
| Lire « exposant plus élevé » sans convention de signe | Certaines études signent l'exposant négativement |
| Lire précédence ou médiation comme cause | Notes rétrospectives, données observationnelles |
| Mettre la vidéo en entrée du modèle | Décidé le 19/11 : la note moyenne de la vidéo seule fait 0,697 sur des vidéos déjà vues, et les signaux n'y ajoutent rien (0,696). Le modèle ne lirait plus la personne. La vidéo reste un repère, montré à côté du modèle, jamais une entrée |

## 5. Références

Profondeur de lecture : **texte** = texte intégral lu en grande partie ; **résumé** = résumé ou page d'accueil ; **extrait** = extrait de moteur de recherche, non ouvert.

| Référence | Usage | Lecture |
|---|---|---|
| [Kluger et al. 2023, Nat Commun](https://pmc.ncbi.nlm.nih.gov/articles/PMC10404236/) | Respiration et exposant | Texte |
| [Grossman et al. 2006, Psychosom Med](https://pubmed.ncbi.nlm.nih.gov/16868273/) | Respiration et arythmie sinusale | Résumé |
| [Bradley et al. 2008, Psychophysiology](https://pmc.ncbi.nlm.nih.gov/articles/PMC3612940/) | Latences pupille, EDA, cœur | Texte |
| [Étude pupille et récit, PMC7993253](https://pmc.ncbi.nlm.nih.gov/articles/PMC7993253/) | DFA pupillaire, rejets | Texte |
| [Borah et al. 2024, bioRxiv](https://www.biorxiv.org/content/10.1101/2024.03.11.584477v1) | Apériodique et arousal, DEAP | Résumé |
| [Khan et al. 2025, arXiv](https://arxiv.org/abs/2508.02417) | Fuite dans DEAP | Résumé |
| [Partition par stimulus, SJTU 2021](https://bcmi.sjtu.edu.cn/~blu/papers/2021/2021-18.pdf) | Validation vidéo laissée dehors | Extrait |
| [Identification de sujets par FOOOF, arXiv 2503.13465](https://arxiv.org/pdf/2503.13465) | Variance propre au sujet | Extrait |
| [EEG-FM-Compass, arXiv 2601.17883](https://arxiv.org/abs/2601.17883) | Modèles de fondation | Résumé |
| [Kałamała et al. 2024, Imaging Neurosci](https://pmc.ncbi.nlm.nih.gov/articles/PMC12235562/) | Exposant biphasique | Texte partiel (rapport antérieur) |
| [Gyurkovics et al. 2022, J Neurosci](https://www.jneurosci.org/content/42/37/7144) | Rotation post-stimulus | Extrait |
| [Rawls et Sponheim 2025, Psychophysiology](https://pmc.ncbi.nlm.nih.gov/articles/PMC12134716/) | SPRiNT événementiel | Texte |
| [Wilson et al. 2022, eLife (SPRiNT)](https://pmc.ncbi.nlm.nih.gov/articles/PMC9467511) | Exposant résolu en temps | Texte |
| [Catrambone et al. 2026, IEEE TBME (PubMed)](https://pubmed.ncbi.nlm.nih.gov/42636116/) ; [DOI](https://doi.org/10.1109/tbme.2026.3727058) | DiCa-BHI | Résumé (PubMed) ; extrait (DOI) |
| [PySDG, GitHub](https://github.com/dtu-digital-health/pysdg) | Couplage dirigé | Texte (README) |
| [Fourcade et al. 2024, bioRxiv](https://www.biorxiv.org/content/10.1101/2024.01.04.574165v1.full) | SDG, HEP et arousal | Texte |
| [Grandy et al. 2016, Sci Rep](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4810375/) | Entropie sur segments discontinus | Extrait |
| [Puissance de la DFA, PLoS One 2017](https://journals.plos.org/plosone/article?id=10.1371%2Fjournal.pone.0174144) | Jonctions de segments | Extrait |
| [Validité de la DFA aux petites échelles, 2022](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8775092/) | Biais d'alpha1 | Extrait |
| [Virjee et al., bioRxiv](https://www.biorxiv.org/content/10.1101/2024.07.23.604405.full) | Méthodes HEP | Texte |
| [Candia-Rivera et al. 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC11732425) | Indices autonomes, durée minimale | Texte (rapport antérieur) |
| [Gil Avila et al. 2025, eLife](https://pmc.ncbi.nlm.nih.gov/articles/PMC11729367) | Multivers apériodique | Texte partiel |
| [Simonsohn et al. 2020, Nat Hum Behav](https://www.doi.org/10.1038/s41562-020-0912-z) | Courbe de spécification | Extrait |
| [Lakens et al. 2018, AMPPS](https://pmc.ncbi.nlm.nih.gov/articles/PMC6412612) | TOST | Extrait |
| [Kruschke 2018, AMPPS](https://www.psychologicalscience.org/journals/ampps/2515245918771304/) | HDI et ROPE | Extrait |
| [Harris, préprint](https://storage.prod.researchhub.com/uploads/papers/2025/11/22/2020_44uWnQ5.11.29.402719v3.full.pdf) | Faux positifs des surrogats | Texte (rapport antérieur) |

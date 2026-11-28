# État de l'art du modèle multimodal : le texte complet (12 au 24 novembre 2026)

Parties 10 à 17 de `docs/STATE_OF_THE_ART.md` avant leur résumé du 25 novembre 2026, sans aucun changement.
Le résumé, en un tableau, est resté dans `docs/STATE_OF_THE_ART.md` (partie 10) avec la liste des références.

## 10. Aligner le cerveau et le corps par apprentissage contrastif

Ajouté le 12 novembre 2026. Idée : deux encodeurs, l'un pour l'EEG, l'autre pour le cœur (ou le corps),
apprennent à reconnaître quels segments ont été enregistrés au même moment, comme CLIP le fait pour une
image et sa légende. L'entraînement ne demande aucune note.

### 10.1 Les modèles existants

| Travail | Ce qu'il aligne | Données | Ce qu'il montre | Lecture |
|---|---|---|---|---|
| [SleepFM](https://arxiv.org/abs/2405.17766) (Thapa et al. 2024) | EEG, ECG, respiration | Plus de 100 000 h de sommeil, 14 000 personnes | Retrouve le bon extrait d'une autre modalité dans 48 % des cas parmi 90 000 | résumé |
| [sleep2vec](https://www.arxiv.org/pdf/2602.13857) (2026) | Neuf modalités de polysomnographie | 42 249 nuits | Étend l'alignement à plus de deux signaux | extrait, préprint |
| [Brant-X](https://arxiv.org/abs/2409.00122) (Zhang et al. 2024) | Un grand encodeur EEG pré-entraîné, avec ECG, EOG ou EMG | EEG d'environ 15 000 personnes pour le pré-entraînement | Alignement à deux échelles : le morceau et la séquence | extrait |
| [Wu et al. 2025](https://papers.miccai.org/miccai-2025/0191-Paper4191.html) (MICCAI) | ECG aligné sur un encodeur EEG pré-entraîné | DREAMER, AMIGOS | Émotion prédite avec l'ECG seul | page de l'article et relectures |
| [PhysioSync](https://arxiv.org/abs/2504.17163) (Cui et al. 2025) | EEG et signaux périphériques | DEAP, DREAMER | Voir 10.3 | partiel, préprint |
| [CTAF](https://arxiv.org/abs/2602.02784) (Khorasani et Demazure 2026) | EEG et périphérie, avec un décalage temporel | K-EmoCon | Mesure la qualité de l'alignement elle-même | résumé, préprint |

- L'alignement cerveau-corps fonctionne très bien à grande échelle, surtout pendant le sommeil. Nos données
  sont environ mille fois plus petites que celles de SleepFM.
- SleepFM remplace l'alignement par paires par un alignement « un contre les autres » : chaque modalité doit
  prédire la moyenne des autres. Les auteurs le trouvent meilleur pour les tâches en aval. C'est la forme
  adaptée à un côté « corps » fait du cœur, de la peau et de la respiration.
- CTAF part du fait que le cerveau et le corps ne sont pas synchrones : le corps répond avec un retard.
  Comparer des fenêtres strictement simultanées peut donc manquer une partie du lien.
- Aucun de ces travaux n'utilise la similarité apprise comme mesure du couplage cerveau-cœur, testée contre
  l'arousal noté sur des personnes jamais vues.

### 10.2 Ce que l'alignement ne peut pas apprendre

[FactorCL](https://arxiv.org/abs/2306.05268) (Liang et al. 2023, NeurIPS ; résumé) : l'apprentissage
contrastif entre deux modalités maximise l'information qu'elles partagent. Il suppose que cette information
commune suffit à la tâche. Quand l'information utile n'est présente que d'un côté, elle est mal apprise.
Les auteurs séparent chaque représentation en une partie commune et une partie propre à la modalité.

Conséquence pour nous : un bon alignement cerveau-cœur ne garantit pas une bonne prédiction de l'arousal.
Si l'arousal se lit surtout dans une seule modalité, il faut une partie propre à chaque modalité, ou une
couche supervisée au-dessus des encodeurs.

### 10.3 Les scores publiés sur l'émotion

- PhysioSync annonce 98 % pour l'arousal sur DEAP quand les mêmes personnes servent à l'entraînement et
  au test, et 65 % ± 8 sur des personnes jamais vues. Les auteurs disent ne pas avoir analysé ce second cas
  en détail. L'article ne précise pas si le découpage sépare les essais.
- [Khan et al. 2025](https://arxiv.org/abs/2508.02417) (résumé, préprint) ont relu 101 études sur DEAP : près
  de 87 % ont au moins une erreur de méthode (fuite par découpage des segments, sélection de variables
  biaisée, réglages mal validés, classes déséquilibrées). Ces erreurs gonflent l'exactitude jusqu'à 46 %.
- DEAP et DREAMER utilisent des extraits d'une minute ou plus et des notes coupées sur un seuil commun à
  tous. Leurs scores ne sont pas comparables à une prédiction sur des vidéos de 10 s, avec une médiane par
  personne (partie 7).

### 10.4 Les raccourcis

- **L'identité de la personne.** [Cheng et al. 2020](https://arxiv.org/abs/2007.04871) (extrait) : un modèle
  contrastif sur des signaux physiologiques apprend d'abord à reconnaître la personne. Ils calculent la perte
  à l'intérieur de chaque personne et ajoutent un apprentissage adverse. Pour un alignement EEG-cœur, cela
  veut dire des exemples négatifs pris chez la même personne, à d'autres moments.
- **Le stimulus partagé.** PhysioSync et [CLISA](https://arxiv.org/abs/2109.09559) (Shen et al. 2022 ;
  extrait) prennent comme paires positives des segments provoqués par le même stimulus. L'alignement repose
  alors sur le stimulus. Pour une mesure du couplage cerveau-cœur, c'est un raccourci à écarter : le début
  d'une vidéo fait réagir les deux signaux en même temps, sans que l'un informe sur l'autre.
- **L'artefact cardiaque dans l'EEG** (partie 5). Aucun des travaux ci-dessus ne dit le contrôler. Un
  encodeur EEG peut retrouver le battement dans l'EEG et s'aligner sur le cœur par ce seul chemin.

### 10.5 Ce que nous en retenons

1. L'alignement contrastif EEG-cœur est faisable et fondé. Sa valeur, pour notre question, est de mesurer
   le couplage ; il n'est pas un moyen sûr de mieux prédire l'arousal.
2. Quatre garde-fous, absents ou partiels dans la littérature : négatifs pris chez la même personne,
   contrôle du rythme des stimuli, contrôle de l'artefact cardiaque, test sur des personnes jamais vues.
3. Trois pistes d'amélioration : un côté « corps » complet avec l'alignement « un contre les autres », un
   décalage temporel entre le cerveau et le corps, et un encodeur EEG déjà pré-entraîné.
4. Les scores réalistes sur des personnes jamais vues restent modestes, même pour les modèles publiés.

## 11. D'autres données pour pré-entraîner l'alignement

Ajouté le 13 novembre 2026. Question : quels enregistrements publics peuvent servir à entraîner
l'alignement cerveau-corps avant de l'appliquer à HABS ? L'alignement ne demande aucune note. Il demande
en revanche que le cerveau et le corps soient enregistrés en même temps chez la même personne : au minimum
l'EEG et le cœur, au mieux aussi la respiration et la peau. Un jeu qui n'a que l'EEG ne peut pas servir à
l'alignement lui-même.

Niveau de lecture : pages des dépôts et résumés, par recherche web. Les chiffres marqués « à vérifier »
diffèrent d'une source à l'autre ou n'ont pas été lus dans l'article d'origine.

### 11.1 EEG, cœur, respiration et peau : les mêmes signaux que HABS

| Jeu | Personnes | Signaux | Tâche | Accès |
|---|---|---|---|---|
| [MPED](https://github.com/Tengfei000/MPED) (Song et al. 2019, IEEE Access) | 23 (30 selon une source, à vérifier) | EEG 62 électrodes, ECG, respiration, peau | 28 vidéos, 7 émotions | Licence à signer et à envoyer aux auteurs |
| MAHNOB-HCI (Soleymani et al. 2012) | 27 exploitables | EEG 32 électrodes, ECG, respiration, peau, température, regard | 20 extraits vidéo | Compte à demander, contrat d'utilisation à signer |
| DEAP (Koelstra et al. 2012) | 32 | EEG 32 électrodes, respiration, peau, pouls au doigt (pas d'ECG) | 40 clips d'une minute | Contrat signé envoyé aux auteurs |
| [MMME](https://arxiv.org/abs/2506.09834) (2025, préprint) | à vérifier | EEG, ECG, pouls, respiration, peau, température | Micro-expressions du visage | Disponibilité non vérifiée |

- MPED est le plus proche de HABS : mêmes quatre signaux, même nombre d'électrodes, vidéos émotionnelles.
- Les trois premiers sont petits (23 à 32 personnes) et demandent un contrat signé, souvent par un
  responsable d'équipe titulaire. Le délai de réponse n'est pas garanti.
- DEAP donne le pouls au doigt à la place de l'ECG. Les intervalles entre battements s'en déduisent, avec
  moins de précision.

### 11.2 EEG et cœur, sans la peau

| Jeu | Personnes | Signaux | Tâche | Accès |
|---|---|---|---|---|
| [BBBD](https://zenodo.org/records/19241964) (Madsen, Kuppa, Parra 2025, préprint bioRxiv) | 178 au total ; 151 avec EEG et ECG, dont 91 avec la respiration | EEG 64 électrodes, ECG, respiration, mouvements des yeux, pupille, tête | Vidéos éducatives d'environ 3 min, attention manipulée | Zenodo, CC BY 4.0, 27 Go, téléchargement direct |
| DENS (Asif, Mishra et al. ; OpenNeuro ds003751) | 40 | EEG haute densité seulement (vérifié le 19/11 : ni ECG ni EMG dans le dépôt) | Films de 60 s, avec notes d'arousal | OpenNeuro, CC0 |
| [EVA-MED](https://arxiv.org/abs/2503.16584) (2025, Scientific Data) | 64 | EEG, ECG, intervalle de pouls | Vidéos émotionnelles et test de stress | Dépôt et licence à vérifier |
| [Pavlov et al. 2022](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9206021/) (OpenNeuro ds003838) | 86 (moins avec tous les signaux) | EEG 64 électrodes, ECG, pouls, pupille | Mémoire de chiffres et repos | OpenNeuro ; licence CC0 ou CC BY-NC selon la source, à vérifier |
| [AMIGOS](https://www.eecs.qmul.ac.uk/mmv/datasets/amigos/index.html) (Miranda-Correa et al. 2021) | 40 | EEG 14 électrodes (à vérifier), ECG, peau | 16 vidéos courtes, 4 longues | Contrat signé |
| DREAMER (Katsigiannis et Ramzan 2018) | 23 | EEG 14 électrodes, ECG | 18 extraits de films | Demande écrite aux auteurs |

- BBBD est le plus grand et le plus ouvert, avec une licence qui n'exige que la citation. Lu dans les
  archives elles-mêmes : la première des cinq expériences n'a que les yeux ; les quatre autres ont l'EEG et
  l'ECG (151 personnes, environ 65 h d'EEG d'après les auteurs) ; seules les deux dernières ont la
  respiration (91 personnes). Les signaux sont à 128 Hz, un fichier par vidéo.
- Ses limites : pas de signal de la peau, respiration absente pour une partie des personnes, et des vidéos
  éducatives, donc peu d'émotion.
- DENS est petit mais libre de droits, avec des films émotionnels.
- AMIGOS et DREAMER utilisent un casque à 14 électrodes : la couverture du scalp est plus pauvre.

### 11.3 Ce qui ne convient pas, ou seulement de loin

- **Casques grand public** : [K-EmoCon](https://arxiv.org/abs/2005.04120) (une électrode),
  [Emognition](https://link.springer.com/10.1038/s41597-022-01262-0) (quatre électrodes),
  [PhyMER](https://sites.google.com/view/phymer-dataset) (14 électrodes). Trop loin d'un EEG à 62 électrodes.
- **Le sommeil** : les corpus de SleepFM (MESA, MrOS, SHHS et d'autres, plusieurs milliers de nuits chacun)
  ont l'EEG, l'ECG et la respiration. L'accès passe par une inscription et une demande par jeu. L'état est
  très différent (sommeil), l'EEG a peu d'électrodes et la peau manque.
- **L'EEG seul** : FACED (123 personnes), le Healthy Brain Network (plus de 3 000 enfants et jeunes,
  128 électrodes, films), LEMON (227 personnes, 62 électrodes, repos ; la physiologie semble enregistrée
  pendant l'IRM et non pendant l'EEG, à vérifier). Ils ne peuvent servir qu'à l'encodeur du cerveau, par
  une autre méthode que l'alignement.
- **Un encodeur EEG déjà pré-entraîné** remplace ce dernier cas : [REVE](https://arxiv.org/abs/2510.21585)
  (NeurIPS 2025) est entraîné sur 25 000 personnes et 60 000 h, accepte n'importe quel montage, et ses
  poids sont publiés. CBraMod et LaBraM sont des alternatives. Les licences des poids restent à lire.

### 11.4 Les obstacles communs

- **Le montage.** Les électrodes diffèrent d'un jeu à l'autre. Une entrée résumée par région du scalp se
  calcule sur tout montage qui couvre ces régions ; une entrée par électrode ne se transfère pas.
- **Les signaux manquants.** Hors MPED et MAHNOB-HCI, il manque au moins un signal. Il faut un alignement
  qui accepte une modalité absente.
- **L'état.** Des vidéos éducatives ou le sommeil ne provoquent pas les mêmes réponses que des vidéos
  émotionnelles. Ce que l'alignement y apprend peut ne pas se transférer.
- **Les droits.** Un contrat signé interdit en général de redistribuer les données. Il faut lire s'il
  autorise la publication de poids entraînés dessus. Chaque jeu doit être cité à chaque usage.
- **La taille.** Les jeux émotionnels ouverts ajoutent quelques dizaines de personnes chacun. Seul BBBD
  approche la taille de HABS. Aucun ne change l'ordre de grandeur.

### 11.5 Ce que nous en retenons

1. Premier choix : BBBD. Ouvert, téléchargeable tout de suite, 151 personnes utilisables, avec deux ou
   trois de nos quatre signaux selon l'expérience.
2. Deuxième choix : DENS, libre de droits, petit, émotionnel.
3. MPED et MAHNOB-HCI sont les plus proches de HABS, mais demandent un contrat signé et un délai.
4. Pour l'encodeur du cerveau seul, un modèle déjà pré-entraîné (REVE) est plus réaliste que de
   pré-entraîner nous-mêmes sur de l'EEG seul.
5. Le sommeil est écarté : trop loin de notre tâche pour le temps qui reste.

## 12. Améliorer le modèle multimodal : ce que propose la littérature

Ajouté le 14 novembre 2026. Question : quelles méthodes publiées peuvent encore améliorer un modèle qui
aligne le cerveau et le corps sans étiquette, puis prédit l'arousal noté sur des personnes jamais vues ?
Les pistes déjà testées chez nous (encodeurs entraînés avec les notes, puissance par électrode, plus
d'enregistrements, moyenne de plusieurs modèles, seuil par personne, alignement plus long) sont décrites
dans `analysis/archive/journal/TRAVAIL_EN_COURS.md` ; elles ne sont pas reprises ici.

Niveau de lecture : résumés et extraits, par recherche web. Les chiffres cités viennent des résumés et
n'ont pas été relus dans les articles.

### 12.1 Le stimulus partagé entre les personnes

- [CLISA](https://arxiv.org/abs/2109.09559) (Shen et al. 2023, IEEE Trans. Affective Computing ; résumé) :
  l'apprentissage contrastif rapproche les EEG de personnes différentes qui regardent le même extrait, et
  éloigne ceux d'extraits différents. Les auteurs annoncent le meilleur score entre personnes sur THU-EP
  (80 personnes) et SEED (15 personnes), et une généralisation à des personnes et à des extraits jamais vus.
- [Madsen et Parra 2022](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9802497/) (PNAS Nexus ; résumé) :
  pendant une vidéo, le rythme cardiaque, le regard, la pupille et l'EEG se synchronisent entre les
  personnes ; la respiration et les mouvements de tête non. La force de cette synchronie suit l'attention.
- La partie 10.4 écartait ce principe pour mesurer le couplage cerveau-cœur, parce qu'il repose sur le
  stimulus. Pour prédire, il est légitime : la réponse commune à une vidéo est justement ce que les notes
  des personnes ont en commun.
- Condition : l'identité de la vidéo sert à l'entraînement, jamais à la prédiction. Il faut décider si
  cela respecte un modèle annoncé « sans la vidéo ».

### 12.2 Ce que chaque modalité sait seule

- FactorCL (partie 10.2) : l'alignement ne garde que l'information commune.
- [CoMM](https://arxiv.org/abs/2409.07402) (Dufumier et al. 2025, ICLR ; résumé) : aligne des versions
  augmentées de la représentation fusionnée, au lieu d'aligner les modalités entre elles. Les parts commune,
  propre et synergique émergent ensemble. Meilleur score sur sept tâches multimodales selon les auteurs.
- [xMAE](https://arxiv.org/abs/2605.00973) (2026, ICML ; résumé) : traiter les modalités comme des vues
  interchangeables est une limite. Le modèle reconstruit une modalité masquée à partir de l'autre (ECG et
  pouls), et dépasse les méthodes d'alignement sur 15 tâches sur 19.
- BraSTORM (AAAI) et PhysioME (extraits) ajoutent une reconstruction masquée dans chaque modalité à
  l'alignement entre modalités. Aucun extrait ne montre la part du gain due à la combinaison.
- Lecture : ajouter à l'alignement un objectif propre à chaque modalité (reconstruction masquée, ou
  contraste entre deux versions augmentées de la même fenêtre).

### 12.3 La cible : classer ou ordonner

- [Yannakakis, Cowie, Busso 2017](https://www.um.edu.mt/library/oar/handle/123456789/29719) (ACII ; résumé) :
  une note d'émotion est fiable comme ordre (plus ou moins que), peu comme valeur absolue.
- Martínez, Yannakakis, Hallam 2014 (IEEE Trans. Affective Computing ; résumé), « Don't classify ratings of
  affect; rank them » : couper les notes en deux classes biaise les modèles ; apprendre des préférences par
  paires est préférable.
- Melhart et Sfikas 2018 (extrait) : sur DEAP et AMIGOS, avec la variabilité cardiaque et la conductance,
  l'apprentissage par préférences donne des modèles d'arousal plus valides que la classification.
- Lecture : une coupe à la médiane jette l'écart entre deux notes. Une perte par paires, à l'intérieur de
  chaque personne, l'utilise. L'évaluation peut rester la classification à la médiane.
- Ces travaux viennent surtout d'un même groupe ; les réplications indépendantes sont moins visibles.

### 12.4 Des encodeurs déjà pré-entraînés

- [EEG-FM-Bench](https://arxiv.org/abs/2508.17742) (2025 ; résumé) : sur 14 jeux et 10 paradigmes, un
  encodeur EEG pré-entraîné et gelé se transfère mal aux tâches nouvelles ; il faut le réentraîner.
  AdaBrain-Bench (extrait) trouve ces modèles au niveau des modèles supervisés classiques sur SEED entre
  personnes.
- [Sarkar et Etemad 2022](https://arxiv.org/abs/2002.03898) (IEEE Trans. Affective Computing ; résumé) : un
  encodeur ECG pré-entraîné à reconnaître des transformations du signal bat l'entraînement supervisé sur
  AMIGOS et SWELL, surtout avec peu d'étiquettes.
- Lecture : le gain d'un encodeur EEG externe est incertain et son coût élevé (montage, réentraînement).
  Un encodeur du cœur pré-entraîné est plus simple à essayer.

### 12.5 Robustesse et petites aides

- **Abandon aléatoire d'une modalité** pendant l'entraînement :
  [un travail sur l'émotion continue](https://arxiv.org/abs/2311.10119) (extrait) rapporte un gain même
  quand toutes les modalités sont présentes, petit pour l'arousal.
- **Augmentations** : abandon d'électrodes, masquage temporel, décalage temporel sont les plus utilisées.
  [Rommel et al. 2022](https://arxiv.org/abs/2206.14483) (extrait) les comparent sur l'EEG ; le choix
  dépend de la tâche, sans gagnant universel.
- **Adaptation à la personne sans étiquette** : la normalisation par personne
  ([Fdez et al. 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC7888301), SEED) bat la normalisation par
  lot ; nous la faisons déjà. Les méthodes d'adaptation au moment du test (BN-adapt, Tent) sont
  documentées pour l'imagerie motrice, pas pour l'émotion.

### 12.6 Le plafond réaliste

- [Une revue de fin 2023](https://arxiv.org/abs/2312.16036) (extrait) : sur des personnes jamais vues,
  l'arousal et la valence prédits depuis l'ECG et la conductance restent entre 56 et 62 %, juste au-dessus
  du hasard, d'un jeu de données à l'autre.
- Avec la partie 10.3, cela situe l'attente : les scores élevés publiés tiennent souvent au protocole.
  Sur des vidéos de 10 s et une médiane par personne, quelques points de gain sont un bon résultat.

### 12.7 Ce que nous en retenons

Par ordre d'intérêt pour notre modèle :

1. **Aligner les personnes sur la même vidéo**, en plus du cerveau sur le corps. C'est la méthode la mieux
   établie entre personnes. Elle demande une décision sur l'usage de l'identité de la vidéo à l'entraînement.
2. **Apprendre l'ordre des notes** à l'intérieur de chaque personne, au lieu des deux classes. Peu coûteux.
3. **Ajouter un objectif propre à chaque modalité** à l'alignement. Coût moyen.
4. **Abandon de modalité et augmentations**. Peu coûteux, gains attendus petits.
5. **Encodeurs externes pré-entraînés**. Coûteux, gain incertain ; le cœur avant le cerveau.

## 13. Réentraîner un encodeur pré-entraîné (fine-tuning)

Ajouté le 15 novembre 2026. Question : quand on dispose d'un encodeur déjà entraîné ailleurs (du cœur ou du
cerveau), comment le réentraîner sur peu de données étiquetées, pour prédire sur des personnes jamais vues,
sans perdre ce qu'il a appris ? Un encodeur du cœur pré-entraîné et gelé a été testé chez nous
(`analysis/heart_encoder.py`, voir `analysis/archive/journal/TRAVAIL_EN_COURS.md`) ; cette partie porte sur l'étape suivante.

Niveau de lecture : résumés et extraits, par recherche web. Les chiffres cités viennent des résumés et
n'ont pas été relus dans les articles.

### 13.1 Gelé ou réentraîné : ce que disent les bancs d'essai

- **EEG.** [Un banc d'essai de 2026](https://arxiv.org/abs/2601.17883) (résumé) compare la tête linéaire
  seule et le réentraînement complet, entre personnes : la tête seule est nettement plus faible sur presque
  tous les jeux, et les modèles spécialisés entraînés de zéro restent compétitifs. EEG-FM-Bench (partie
  12.4) conclut de même.
- [Kommineni et al. 2026](https://arxiv.org/abs/2605.28563) (résumé) évaluent LaBraM, CSBrain et CBraMod
  avec peu de données, peu de canaux et peu de paramètres entraînés : les modèles pré-entraînés gagnent sur
  les tâches à long contexte (sommeil, santé mentale), pas sur les fenêtres courtes ni avec peu de canaux,
  où les modèles supervisés font aussi bien avec bien moins de paramètres.
- **ECG.** HuBERT-ECG (Coppola et al. 2024, doi:10.1101/2024.11.14.24317328 ; fiche du modèle) est évalué
  par réentraînement supervisé sur 21 jeux, pas gelé. [BenchECG](https://arxiv.org/abs/2509.10151) (extrait)
  donne les réglages usuels : pas d'apprentissage de l'encodeur vers 1e-5, décroissance du pas par couche
  de 0,75, abandon de chemins élevé.
- Lecture : un encodeur gelé qui n'apporte rien n'est pas une surprise. Mais nos fenêtres sont courtes
  (15 s) et notre cœur n'a qu'une dérivation : c'est le cas où ces modèles aident le moins.

### 13.2 Le réentraînement complet peut abîmer l'encodeur

- [Kumar et al. 2022](https://arxiv.org/abs/2202.10054) (ICLR ; résumé) : avec une tête initialisée au
  hasard, les premières mises à jour déforment les couches pré-entraînées. Sur 10 jeux avec changement de
  distribution, le réentraînement complet gagne 2 points sur des données semblables à l'entraînement et en
  perd 7 sur des données différentes, par rapport à la tête seule. Remède : entraîner la tête d'abord,
  puis tout le réseau (LP-FT). Résultats en vision.
- [Lee et al. 2023](https://arxiv.org/abs/2210.11466) (ICLR ; extrait), « surgical fine-tuning » : ne
  réentraîner qu'un sous-ensemble de couches égale ou dépasse le réentraînement complet sous changement
  de distribution. Quand le changement porte sur l'entrée (capteur, bruit), ce sont les premières couches
  qu'il faut réentraîner.
- [WiSE-FT](https://arxiv.org/abs/2109.01903) (Wortsman et al. 2022 ; extrait) : faire la moyenne des
  poids avant et après réentraînement garde la robustesse du modèle de départ.
- La pénalité L2-SP retient les poids près de leur valeur pré-entraînée ;
  [une variante de 2024](https://arxiv.org/abs/2411.01713) (NeurIPS ; extrait) ne l'applique qu'à
  certaines couches et trouve ce choix décisif.
- Lecture : prédire sur des personnes jamais vues est un changement de distribution. Le réentraînement
  complet sans précaution est le réglage le plus risqué pour nous.

### 13.3 Réentraîner peu de paramètres (LoRA, adaptateurs)

- [Lee et al. 2025](https://arxiv.org/abs/2507.01196) (ICML ; résumé) : sur LaBraM, LoRA au rang 2 réduit
  les paramètres entraînés d'environ 5,8 millions à 68 000 pour un score moyen comparable ; adapter aussi
  les convolutions et les couches denses aide. Leur conclusion générale est sévère : ces grands modèles
  dépassent à peine les modèles classiques.
- [Un travail de 2026 sur l'ECG](https://arxiv.org/abs/2604.23385) (résumé) : LoRA sur les projections
  d'attention reste loin du réentraînement partiel (les dernières couches), qui donne le meilleur score.
  Jeu de 100 000 tracés : rien n'est dit du cas à peu d'étiquettes.
- Lecture : LoRA réduit le coût et le risque de sur-apprentissage, sans avantage de score démontré. Le
  réentraînement partiel des dernières couches est le concurrent sérieux.

### 13.4 Adapter l'entrée : le cas d'une seule dérivation

- [CogAdapt](https://arxiv.org/abs/2605.22774) (Mousavi et al. 2026, préprint ; résumé) : un encodeur ECG
  clinique à 12 dérivations ne s'applique pas tel quel à un capteur porté. Un adaptateur appris projette
  les 3 dérivations du capteur vers les 12 attendues, puis l'encodeur est dégelé couche par couche, de la
  dernière à la première. Évaluation en laissant une personne de côté, charge cognitive : au-dessus des
  modèles entraînés de zéro selon les auteurs.
- C'est le travail le plus proche de notre cas (une dérivation, tâche non clinique, personnes jamais
  vues). Préprint, deux jeux, pas de réplication.

### 13.5 Réentraîner avec l'objectif du pré-entraînement

- [FLYP](https://arxiv.org/abs/2212.00638) (Goyal et al. 2023, CVPR ; résumé) : pour un modèle de type
  CLIP, continuer avec la perte contrastive du pré-entraînement, les étiquettes servant de seconde vue,
  bat le réentraînement classique et LP-FT sur des données différentes de l'entraînement, et avec peu
  d'exemples. Résultats en vision.
- Pour l'émotion depuis le cœur, Sarkar et Etemad (partie 12.4) pré-entraînent puis réentraînent sur les
  jeux cibles. [Behinaein et al. 2021](https://arxiv.org/abs/2108.09737) (extrait) : sur WESAD, calibrer
  sur 10 % des données de la personne testée fait passer le score de 80 à 91 % ; ce gain vient de données
  de la personne, que nous n'avons pas au moment de prédire.
- Aucune comparaison contrôlée gelé contre réentraîné n'a été trouvée pour l'arousal entre personnes.

### 13.6 Ce que nous en retenons

Si nous réentraînons un encodeur externe, par ordre de prudence :

1. **Tête d'abord, encodeur ensuite** (LP-FT), avec un pas d'apprentissage de l'encodeur très petit et
   décroissant vers les premières couches.
2. **Ne dégeler qu'une partie** : les dernières couches, ou la première (l'entrée) si l'écart vient du
   capteur, ce qui est notre cas pour le cœur.
3. **Garder l'objectif d'alignement** pendant le réentraînement plutôt que les notes seules : c'est ce que
   notre modèle fait déjà avec ses propres encodeurs.
4. **LoRA** si la mémoire ou le sur-apprentissage l'imposent ; pas de gain de score attendu.

Attente réaliste : les bancs d'essai situent le gain du réentraînement sur les tâches longues et bien
dotées en canaux. Sur des fenêtres de 15 s, une dérivation et le plafond de la partie 12.6, un gain est
possible mais incertain. Un réentraînement ouvre aussi beaucoup de réglages : il faut en fixer un seul
avant de lancer, comme pour les autres pistes.

## 14. Entraîner correctement le modèle multimodal

Ajouté le 16 novembre 2026. Question : comment entraîner et évaluer un modèle d'alignement
contrastif sur peu de personnes, pour prédire sur des personnes jamais vues, sans se tromper sur
son score ? Cette partie ne contient aucun résultat de nos données. Elle compare les pratiques
publiées à notre recette, telle qu'elle est écrite dans le code.

Niveau de lecture : résumés et extraits, par recherche web. Les chiffres cités viennent des résumés et
n'ont pas été relus dans les articles.

**Notre recette** (`analysis/align.py`, `analysis/fusion.py`, `analysis/pretrain.py`) :
- trois convolutions par modalité, espace commun de 32 dimensions ;
- perte InfoNCE « une modalité contre la moyenne des autres », avec une température apprise ;
- les négatifs d'une fenêtre sont les autres fenêtres **de la même session** dans le lot : 8 sessions et
  16 fenêtres par session, donc 15 négatifs par fenêtre ;
- fenêtres de 15 s prises toutes les 5 s, donc deux fenêtres voisines se recouvrent de 10 s ;
- AdamW, pas de 10⁻³ constant, décroissance des poids de 10⁻⁴, 40 époques fixes, sans arrêt précoce ;
- 5 groupes de participants, puis une régression logistique sur l'espace appris ; moyenne de 5 graines.

### 14.1 Choisir les réglages sans toucher aux données de test

- [Del Pup et al. 2025](https://arxiv.org/abs/2505.13021) (préprint ; résumé), plus de 100 000 modèles
  EEG entraînés : il faut séparer par personne, et les validations imbriquées (une boucle interne pour
  choisir, une boucle externe pour évaluer) sont plus fiables. Sans elles, la sélection fuit et
  favorise les gros modèles qui sur-apprennent le jeu de validation.
- [Cawley et Talbot 2010](https://www.jmlr.org/papers/v11/cawley10a.html) (*JMLR* 11 ; résumé) :
  choisir un modèle sur un critère estimé sur peu de données sur-apprend ce critère, et la perte qui en
  résulte peut être grande. Dans un chapitre de 2012, Cawley ajoute que le risque grandit quand les
  données sont peu nombreuses et quand on règle beaucoup d'hyperparamètres. Remèdes : peu de réglages,
  arrêt précoce de la sélection elle-même.
- Lecture pour nous : chaque variante de l'alignement a été comparée sur les mêmes groupes de test.
  Même avec une règle écrite avant chaque lancement, choisir parmi elles revient à sélectionner sur le
  test. La règle stricte (intervalle excluant zéro) limite le risque ; elle ne l'annule pas.

### 14.2 Mesurer la variance d'un entraînement à l'autre

- [Bouthillier et al. 2021](https://arxiv.org/abs/2103.03098) (MLSys ; résumé) : le tirage des données,
  l'initialisation et les hyperparamètres font varier les résultats de façon notable. Pour affirmer
  qu'une méthode en bat une autre, il faut faire varier ces sources, pas seulement la graine.
- [Morin et Willetts 2020](https://arxiv.org/abs/2001.11396) (résumé) : sur 50 réseaux entraînés avec la
  même graine et le même ordre des lots, la seule non-reproductibilité de la carte graphique explique
  environ 74 % de la variance de l'exactitude. Les petits écarts de calcul grossissent pendant
  l'entraînement.
- Lecture pour nous :
  - comparer deux versions entraînées sur le même matériel (notre référence a été entraînée sur le
    processeur, les variantes récentes sur la carte graphique) ;
  - rapporter l'écart entre graines, pas seulement la moyenne ;
  - garder les comparaisons appariées par graine, comme nous le faisons.

### 14.3 La perte contrastive avec peu de négatifs

- InfoNCE apprend en distinguant la bonne paire des négatifs du lot : il lui faut beaucoup de négatifs.
- [SigLIP](https://arxiv.org/abs/2303.15343) (Zhai et al. 2023, ICCV ; résumé) : une perte sigmoïde, qui
  juge chaque paire seule, fait nettement mieux que la perte softmax pour des lots de moins de 16 000
  paires. [SigCLR](https://arxiv.org/abs/2410.17427) (préprint ; extrait) ne trouve qu'un petit avantage
  en vision auto-supervisée.
- Lecture pour nous : avec 15 négatifs par fenêtre, nous sommes très loin des lots où InfoNCE est
  efficace. Deux leviers sans hyperparamètre nouveau : la perte sigmoïde, ou des négatifs pris dans
  plusieurs sessions.
- **Mais** les négatifs entre sessions ont été écartés exprès : deux personnes qui regardent la même
  vidéo ont des réponses semblables (partie 12.1), et seraient de faux négatifs. Il faudrait alors
  exclure les paires de même vidéo, comme le fait
  [un travail de recherche de textes par l'EEG](https://arxiv.org/abs/2412.06695) (extrait), qui retire
  des négatifs les essais d'autres personnes sur le même texte.

### 14.4 Les faux négatifs dans la session

- Aucun travail trouvé ne traite le cas exact de fenêtres de la même session qui se recouvrent.
- Lecture pour nous, inférence de ce travail : deux fenêtres voisines partagent 10 s sur 15. Si elles
  tombent dans le même lot, la perte demande de les séparer alors qu'elles se ressemblent par
  construction : c'est un faux négatif. Avec 16 fenêtres tirées sur une centaine par session, cela
  arrive dans une partie des lots.
- Correction simple, sans réglage à choisir : retirer des négatifs les fenêtres qui se recouvrent, ou
  tirer des fenêtres qui ne se recouvrent pas.

### 14.5 La recette d'optimisation

| | BENDR (EEG contrastif) | NeuralBench (banc d'essai EEG) | Nous |
|---|---|---|---|
| Optimiseur | Adam | AdamW | AdamW |
| Pas d'apprentissage | selon le jeu | 10⁻⁴ | 10⁻³ |
| Décroissance des poids | 0,01 | 0,05 | 10⁻⁴ |
| Calendrier | montée linéaire sur 5 à 10 % des pas, puis cosinus | montée sur 10 %, puis cosinus | constant |
| Arrêt | nombre de pas fixé | au plus 50 époques, arrêt précoce sur la validation (patience 10) | 40 époques fixes |
| Température | 0,1 | | apprise, de 1 à 100 |

Sources : [BENDR](https://arxiv.org/abs/2101.12037) (Kostas et al. 2021 ; extrait),
[NeuralBench](https://arxiv.org/abs/2605.08495) (2026, préprint ; extrait).

- Lecture pour nous : notre décroissance des poids est 100 à 500 fois plus faible que ces recettes, et
  notre pas est constant. Une montée puis un cosinus, avec une décroissance de 0,01 à 0,05, est la
  recette la plus courante.
- L'arrêt précoce demande un jeu de validation pris dans les participants d'entraînement de chaque
  groupe, jamais dans le groupe de test (partie 14.1).
- Ces recettes viennent de grands jeux de données ; aucune n'est réglée pour un petit jeu.

### 14.6 Généraliser à des personnes jamais vues

- [Li et al. 2022](https://arxiv.org/abs/2204.09016) (résumé) comparent des méthodes de généralisation de
  domaine pour l'émotion en EEG, chaque personne étant un domaine, avec l'entraînement simple sur toutes
  les personnes (ERM) comme base.
- Souvenir non vérifié par cette recherche : en vision, Gulrajani et Lopez-Paz (2021, *In search of lost
  domain generalization*) trouvaient l'ERM aussi bon que la plupart des méthodes spécialisées, sous un
  protocole commun.
- [Cheng et al. 2020](https://arxiv.org/abs/2007.04871) (partie 10) : une perte contrastive propre à la
  personne et un terme qui rend l'espace indépendant de la personne.
- Lecture pour nous : nous centrons déjà chaque personne. Les méthodes spécialisées n'ont pas de gain
  démontré face à un entraînement simple bien réglé.

### 14.7 Ce que nous en retenons

Par ordre d'importance :

1. **Arrêter de choisir sur les groupes de test.** Tout nouveau réglage se choisit dans une boucle
   interne, sur les seuls participants d'entraînement de chaque groupe, et le score final se lit une
   seule fois. Nos participants d'exploration ont déjà servi une fois (14/11) ; il ne reste de données
   jamais vues que les 29 participants de la plateforme.
2. **Comparer sur le même matériel**, en mode déterministe, et rapporter l'écart entre graines.
3. **Retirer les faux négatifs qui se recouvrent** (partie 14.4) : une correction de principe, sans
   réglage à choisir.
4. **Plus de négatifs ou une perte sigmoïde** (partie 14.3), en excluant les paires de même vidéo.
5. **Montée puis cosinus, décroissance de 0,01 à 0,05, arrêt précoce sur une validation interne**
   (partie 14.5).

Les points 3 à 5 seraient de nouveaux essais sur les mêmes essais de confirmation. Pour qu'ils
comptent, ils doivent être choisis dans une boucle interne (point 1). À défaut, les présenter dans
l'article comme la recette à essayer sur de nouvelles données, pas comme un résultat.

## 15. Combiner les modèles : pourquoi les poids appris n'ont pas aidé, et quoi essayer

Ajouté le 20 novembre 2026, après le dix-septième test (`analysis/stack.py --learned-weights`) : les
poids choisis dans une boucle interne font −0,4 point (graines 1 à 5) et −0,1 point (6 à 10) face à la
moyenne simple du modèle combiné. Niveau de lecture : résumés et extraits, par recherche web.

### 15.1 Le « puzzle de la combinaison » : un résultat attendu

- En prévision, la moyenne simple bat souvent les poids « optimaux » estimés : c'est le *forecast
  combination puzzle* ([Elliott, UCSD](https://econweb.ucsd.edu/~gelliott/Combination.pdf) ;
  [Qian et al. 2019, *Econometrics*](https://doaj.org/article/f822f1fec1fd4fa8910b85bbb692dd52) ;
  [Chan et Pauwels, MODSIM 2015](https://www.mssanz.org.au/modsim2015/E5/chan.pdf)).
- L'explication la plus citée est l'erreur d'estimation des poids (Smith et Wallis 2009). Quand les
  modèles sont tous faibles, les vrais poids optimaux sont proches de l'égalité (Huang et Lee 2010) : il
  n'y a presque rien à gagner, et tout à perdre en variance.
- Nos quatre modèles sont faibles (0,55 à 0,56) et corrélés ; les poids choisis variaient d'un groupe de
  participants à l'autre. C'est le cas décrit.
- Sur des signaux physiologiques avec peu de personnes, le vote doux à poids égaux stabilise les
  prédictions ([arXiv 2609.20991](https://arxiv.org/pdf/2609.20991)) ; le risque de surapprentissage des
  combinaisons apprises est noté par [Sensors 2022](https://mdpi.com/1424-8220/22/15/5611).

### 15.2 Ce qui peut encore aider la combinaison

1. **Moyenner les logits, ou calibrer avant de moyenner.** Sur des ensembles hétérogènes, la moyenne des
   probabilités brutes fait le moins bien ; celle des logits le mieux, la moyenne calibrée entre les deux
   ([arXiv 2607.05019](https://arxiv.org/pdf/2607.05019) ; calibration avant combinaison :
   [PMC7791789](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7791789/)). Chez nous, les arbres boostés et
   les membres alignés n'ont pas la même échelle. Sans poids à estimer : pas de boucle interne.
2. **Moyenne des rangs dans la séance.** Chaque modèle converti en rang à l'intérieur de sa séance, puis
   moyenné. Notre cible est déjà un ordre (au-dessus de la médiane de la personne), et le rang supprime le
   problème d'échelle. Proposition de notre part : aucune source ne la compare à la moyenne calibrée.
3. **Retrait d'un faible**, plutôt que des poids continus (sélection de modèles avant la moyenne, Qian
   et al. 2019). Quatre choix seulement, donc peu de variance ; mais déjà approché par les poids appris.

### 15.3 Ce qui peut aider les modèles eux-mêmes

- **Apprendre l'ordre des notes** (partie 12.3) : un objectif de classement par paires, ajouté à la
  classification, améliore les modèles d'affect neurophysiologiques
  ([Yannakakis et al. 2017](https://www.um.edu.mt/library/oar//bitstream/123456789/29719/1/The_ordinal_nature_of_emotions_2017.pdf) ;
  [« Don't classify ratings of affect; rank them »](https://www.um.edu.mt/library/oar/bitstream/123456789/29597/1/Dont_classify_ratings_of_affect_rank_them.pdf) ;
  [PREFAB, CHI 2026](https://arxiv.org/pdf/2601.13904)). Non testé chez nous.
- **Adaptation à la personne sans étiquette au moment du test.** Les travaux récents restent sur l'EEG
  ou sur SEED ([HADUA](https://arxiv.org/html/2601.21488v1) ; [UF-AMA](https://arxiv.org/pdf/2606.00170) ;
  [arXiv 2511.22030](https://arxiv.org/abs/2511.22030v1)). Notre recentrage par séance en est la forme la
  plus simple ; aucun résultat publié ne montre mieux pour l'arousal noté.
- **Arbres d'ensemble** sur petits jeux physiologiques : ExtraTrees en tête selon
  [Synheart](https://arxiv.org/html/2511.06231v1), mieux que l'apprentissage profond. Un cinquième membre
  possible, mais même famille que les arbres boostés.

### 15.4 Ce que nous en retenons

- Garder la moyenne simple. Ne plus chercher de poids.
- Si un dix-huitième test est fait, **la moyenne des logits** (ou des rangs dans la séance) est le seul
  changement de la combinaison sans paramètre à estimer, donc le moins exposé au hasard.
- Le gain le plus plausible ailleurs reste **l'objectif d'ordre** à l'intérieur de chaque personne.
- Chaque test de plus sur les mêmes essais affaiblit la lecture des précédents (partie 14.1) : un écart
  de moins d'un point ne se lit pas seul.

## 16. Améliorer les modèles eux-mêmes, après vingt tests

Ajouté le 20 novembre 2026. Vingt changements ont été testés sur les mêmes essais ; le dernier livré est
le modèle combiné (0,561). Les quatre derniers (poids appris, logits, ordre des notes, dix graines) n'ont
rien donné, et deux entraînements identiques s'écartent de 0,4 point. La partie 15 traitait la
combinaison ; celle-ci cherche ce qui reste **non testé** dans les entrées, la cible et l'entraînement.
Niveau de lecture : résumés et extraits, par recherche web.

### 16.1 Ce qui a déjà été testé (pour ne pas le refaire)

Alignement (plus long, plus de données dont BBBD et Pavlov, entre personnes, objectif propre à chaque
modalité, modalité abandonnée, corps décalé, négatifs, perte sigmoïde, recette d'optimisation),
encodeurs pré-entraînés (figés, deux couches, LoRA), encodeurs entraînés avec les notes, puissance par
électrode, seuil par personne, recentrage par séance, ordre des notes (seul puis dans le combiné),
combinaisons (moyenne, poids, logits), nombre de graines.

### 16.2 La conductance : séparer la réponse rapide du niveau lent

- La conductance mélange un niveau lent (tonique) et des réponses rapides liées aux événements
  (phasiques). Les méthodes de référence extraient la part phasique par déconvolution
  ([Benedek et Kaernbach 2010](https://pure.mpg.de/pubman/item/item_2615359_3/component/file_2621040/RD_Modelling_2010.pdf))
  ou par un modèle de convolution des réponses à un événement
  ([Bach et al., PsPM](https://discovery.ucl.ac.uk/id/eprint/10070115/1/Bach_PsPM_Review_007_online.pdf)).
- Nos mesures de la peau (`extraction/peripheral.py`) comparent des moyennes de fenêtres ; aucune
  déconvolution. Sur 10 s, la réponse phasique est justement ce qui suit la vidéo.
- Coût faible (une mesure de plus par essai, pour la régression et les arbres) ; gain incertain.

### 16.3 La pupille : la lumière de la vidéo

- La pupille répond d'abord à la luminance de l'écran ; la réponse à l'arousal est plus petite. Un
  coéquipier a déjà construit une pupille corrigée de la luminance (Stimulus Q3c, sur `main`).
- **Décision requise** : la luminance vient de la vidéo. La règle du 19/11 interdit la vidéo en entrée ;
  une correction physique de la pupille par la luminance en est-elle ? À trancher avant tout test.
- Le couplage pupille-conductance a un décalage d'environ 2,5 s
  ([PMC3950210](https://pmc.ncbi.nlm.nih.gov/articles/PMC3950210)) ; nos fenêtres le permettent déjà.

### 16.4 Des cibles auxiliaires disponibles à l'entraînement

- Les tables d'entraînement donnent aussi la valence, la dominance et l'étiquette d'émotion. Les
  apprendre en même temps que l'arousal (apprentissage multitâche) peut régulariser un modèle entraîné
  sur peu d'exemples par personne.
- Les preuves entre personnes sont minces : [MuMTAffect](https://arxiv.org/abs/2509.04254) aide surtout
  quand une modalité manque et ne teste pas la généralisation à de nouvelles personnes ; MADA (EEG)
  mêle multitâche et adaptation de domaine, sans isoler le premier.
- Coût moyen (la tête de régression seulement, sur les représentations gardées) ; gain incertain.

### 16.5 Le bruit des notes

- Une note globale d'une vidéo peut s'écarter de ce que la personne a ressenti seconde après seconde
  ([arXiv 2507.10895](https://arxiv.org/html/2507.10895v1)). Les pertes robustes au bruit (erreur
  absolue, entropie croisée généralisée) sont un compromis connu ; d'autres travaux gardent le
  désaccord comme une incertitude ([arXiv 2209.15449](https://arxiv.org/html/2209.15449v2)).
- Chez nous : les essais proches de la médiane de la personne sont les plus bruités. **Pondérer chaque
  essai par la distance de sa note à la médiane** (ou retirer les notes égales à la médiane) est la
  forme la plus simple ; non testée. L'évaluation reste inchangée.

### 16.6 Des représentations invariantes à la personne

- L'entraînement adversarial retire de la représentation ce qui identifie la personne
  ([CT-ELCAN, 2025](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12109479/), validation en laissant une
  personne de côté ; [RSM-CoDG](https://arxiv.org/html/2601.15615v1)). Les auteurs signalent son
  instabilité : être discriminant pour l'émotion et invariant à la personne se contredit en partie.
- Notre centrage par personne et le recentrage par séance en sont la forme simple. Coût élevé
  (réentraîner les encodeurs), et le bruit d'entraînement mesuré (0,4 point) le rendrait difficile à lire.

### 16.7 Ce que nous en retenons

Par ordre proposé, du moins cher au plus cher :

1. **Pondérer les essais par l'écart de la note à la médiane** (16.5). Aucun encodeur à réentraîner,
   la question touche directement la cible coupée à la médiane.
2. **Réponse phasique de la conductance** (16.2). Une mesure de plus, propre au corps.
3. **Cibles auxiliaires** valence et dominance (16.4), sur les représentations gardées.
4. **Pupille corrigée de la luminance** (16.3), seulement si l'équipe décide qu'elle respecte la règle
   « sans la vidéo ».
5. Représentations invariantes à la personne (16.6) : à écarter d'ici le 30/11.

Prudence : chaque test est le vingt-et-unième ou plus sur ces essais, et le hasard de l'entraînement
(0,4 point) dépasse les gains récents. Un gain futur devra le dépasser nettement sur les deux séries de
graines.

## 17. Une architecture prédictive à plongements joints (JEPA) à côté de l'alignement contrastif

Ajouté le 24 novembre 2026, avant tout code et tout lancement du quarante-deuxième test, pour en fixer
les réglages. Niveau de lecture : texte complet pour ECG-JEPA et S-JEPA ; pour BYOL, SimSiam, I-JEPA et
V-JEPA, les 40 000 premiers caractères mot à mot, le reste en résumé (marqué « résumé » ci-dessous) ;
pour LeJEPA, l'article sur l'effondrement précoce (ICLR 2026) et LeNEPA, le résumé ou une partie du
texte ; TS-JEPA n'a pas pu être lu.

### 17.1 Ce qu'est une JEPA, et ce qui change pour nous

Notre alignement apprend par contraste (InfoNCE) : une fenêtre doit être reconnue parmi des négatifs, et
les vidéos sœurs ou les fenêtres voisines sont de faux négatifs (partie 12.1). Une JEPA n'a pas de
négatifs : un prédicteur produit, dans l'espace latent, le plongement d'une partie cachée, donné par un
encodeur cible qui suit l'encodeur entraîné par moyenne mobile (EMA) et ne reçoit pas de gradient
(I-JEPA, [Assran et al. 2023](https://arxiv.org/abs/2301.08243) ; V-JEPA,
[Bardes et al. 2024](https://arxiv.org/abs/2404.08471)). La « partie cachée » est chez nous une modalité
entière : le prédicteur lit la moyenne des autres modalités de la même fenêtre.

### 17.2 Ce qui existe sur des signaux proches

| Travail | Signal | Données de pré-entraînement | Réglages | Ce qu'il en dit |
|---|---|---|---|---|
| ECG-JEPA ([Kim 2024](https://arxiv.org/abs/2410.08559)) | ECG 12 dérivations, 10 s | ≈ 174 000 enregistrements | EMA 0,996 → 1 linéaire ; prédicteur 6 couches, moitié de la largeur de l'encodeur ; smooth L1 ; AdamW 2,5e-5, décroissance des poids 0,05 ; 100 époques ; masque aléatoire 60-70 % | Un masque élevé aide (AUC 0,884 à 0,909) ; ni l'EMA ni la profondeur du prédicteur ne sont testées |
| S-JEPA ([Guetschel et al. 2024](https://arxiv.org/abs/2403.11772)) | EEG 62 voies | 40 sujets, 36 576 exemples | EMA sans valeur donnée ; prédicteur à 4 couches ; perte L1 ; jetons de 64 dimensions | La taille du masque spatial ne change rien ; la longueur des exemples compte |
| PhysioJEPA ([Fox et al. 2026](https://proceedings.mlr.press/v297/fox26a.html), résumé) | pression, ECG, PPG en soins intensifs | 30 min par segment | — | Mieux qu'ECG-JEPA et qu'un réseau supervisé sur le risque |
| EEG-VJEPA ([2025](https://arxiv.org/abs/2507.03633), résumé) | EEG traité comme une vidéo | — | — | Première adaptation de V-JEPA à l'EEG |

Aucune JEPA **entre modalités** sur EEG et corps n'a été trouvée, ni aucune sur la conductance de la
peau. Aucune ne pré-entraîne sur aussi peu de données que nous (≈ 435 sessions par pli).

### 17.3 Ce que disent les études de réglage, appliqué à notre cas

Notre cas : de petits encodeurs convolutifs (3 couches, 32 dimensions, sans normalisation de lot), des
lots de 128 fenêtres (8 sessions × 16), AdamW 1e-3 constant, 40 époques, soit **environ 2 200 pas par
pli**, contre des dizaines de milliers dans les articles cités.

- **Moyenne mobile de la cible.** Valeur de base 0,996 pour BYOL ([Grill et al. 2020](https://arxiv.org/abs/2006.07733),
  mot à mot), I-JEPA et ECG-JEPA ; 0,998 pour V-JEPA (résumé), montée à 1. Sur un entraînement plus court
  (300 époques), BYOL trouve 0,99 meilleur que 0,999 et 0,9 (72,5 contre 69,8 et 68,4 ; résumé). Avec
  2 200 pas, une base de 0,996 laisse la cible avec une demi-vie d'environ 170 pas, puis la fige ; 0,99
  (demi-vie ≈ 70 pas) suit mieux un entraînement aussi court. L'article sur l'effondrement précoce (ICLR
  2026, résumé) observe une phase d'effondrement de « milliers de pas » sur des capteurs, liée à
  l'interaction entre la moyenne mobile et le masque : c'est l'ordre de grandeur de tout notre
  entraînement. **Choix : base 0,99, montée à 1 par un cosinus (BYOL).**
- **Prédicteur.** BYOL : deux couches linéaires, normalisation de lot et ReLU entre elles ; deux couches
  font mieux qu'une ou trois (71,5 et 71,4 contre 72,5 ; résumé). SimSiam ([Chen et He 2021](https://arxiv.org/abs/2011.10566),
  mot à mot) : sans prédicteur ou avec un prédicteur figé, effondrement (0,1 et 1,5 contre 67,7). Les
  prédicteurs à transformeur (I-JEPA, ECG-JEPA) servent à placer des morceaux masqués dans le temps,
  ce dont nous n'avons pas besoin. **Choix : Linear 32 → 128, normalisation de lot, ReLU, Linear 128 → 32.**
- **Perte.** Nos plongements sont de norme 1 ; la perte cosinus 2 − 2 cos (BYOL, SimSiam) leur va.
  V-JEPA prend L1, « plus stable » que L2, mais sur des plongements non normés. SimSiam : la version
  symétrique fait mieux que l'asymétrique (68,1 contre 64,8, mot à mot) ; chez nous, chaque modalité
  est prédite à son tour, ce qui est symétrique. **Choix : 2 − 2 cos, moyenne sur les quatre modalités.**
- **Taux d'apprentissage du prédicteur.** SimSiam : un taux constant pour le prédicteur fait aussi bien ou
  mieux qu'un taux qui décroît (68,1 contre 67,7, mot à mot). Notre taux est déjà constant. **Inchangé.**
- **Taille des lots.** BYOL et SimSiam perdent peu à 128 (69,6 contre 72,5 pour BYOL, résumé ; 67,3 contre
  68,1 pour SimSiam, mot à mot), car ils n'ont pas de négatifs à comparer. **Inchangé (128 fenêtres).**
- **Décroissance des poids et durée.** ECG-JEPA et I-JEPA prennent 0,04 à 0,4 ; LeNEPA note qu'une JEPA
  met 5 000 à 10 000 pas à atteindre 80 % de son gain, plus que notre entraînement entier. Changer la durée
  ou la décroissance changerait deux choses à la fois, et nos essais d'un alignement plus long (−0,004)
  et d'une décroissance plus forte (−0,002) n'ont rien donné. **Inchangés : 40 époques, 1e-4.** C'est la
  limite principale du test : une JEPA trop peu entraînée peut échouer pour cette seule raison.
- **Empêcher l'effondrement sans moyenne mobile.** LeJEPA ([Balestriero et LeCun 2025](https://arxiv.org/abs/2511.08544), résumé)
  remplace la cible et l'arrêt du gradient par un terme qui rend les plongements gaussiens isotropes
  (SIGReg), avec un seul hyperparamètre ; LeNEPA ([2026](https://huggingface.co/papers/2607.00958), en
  partie) l'applique aux séries temporelles. VICReg ([Bardes et al. 2022](https://arxiv.org/abs/2105.04906))
  fait de même pour la variance de chaque dimension. **Gardé comme repli unique, si l'effondrement est
  constaté sans aucune note : le terme de variance de VICReg, poids 1.**

### 17.4 Ce qu'on peut en attendre

Les JEPA physiologiques publiées gagnent avec des centaines de milliers d'exemples et des encodeurs de
dizaines de millions de paramètres ; nous avons ≈ 435 sessions et un encodeur de quelques dizaines de
milliers. Aucun travail ne montre qu'une JEPA bat l'apprentissage contrastif à cette échelle. Le résultat
le plus probable est nul, comme pour les autres changements de l'objectif (SigLIP −0,002, modalité
abandonnée −0,008). Le test reste utile : il dit si les faux négatifs de l'alignement limitent le modèle.

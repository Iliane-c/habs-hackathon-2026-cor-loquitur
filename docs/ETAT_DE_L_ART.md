# État de l'art : arousal, dynamique apériodique du cerveau et du cœur, et leur couplage

*Cor Loquitur. Rédigé du 7 au 12 novembre 2026, condensé et mis à jour le 12 novembre 2026. Les recherches ne sont pas
systématiques. Le niveau de lecture de chaque source est indiqué : « texte » (lu), « partiel », « résumé »,
« extrait » (texte d'un moteur de recherche) ou « préprint » (sans relecture par les pairs). Seule la
partie 10 renvoie à nos résultats.*

## Synthèse

- **La question.** L'arousal émotionnel modifie-t-il ensemble la dynamique apériodique (1/f) du cerveau et
  celle du cœur ? Et comment chaque organe prédit-il l'autre ?
- **L'exposant EEG et l'arousal noté.** Une seule étude teste ce lien essai par essai : Borah et al. 2025,
  sur DEAP. Elle trouve que plus d'arousal donne un spectre plus raide, mais l'effet est faible et
  marginal. Ce sens contredit la lecture dominante, « plus d'éveil, spectre plus plat », établie entre des
  états très éloignés (veille, sommeil, anesthésie).
- **Le cœur sur 10 s.** Aucune mesure d'échelle 1/f cardiaque n'est validée sur 14 battements. Par essai, on
  s'en tient à la fréquence cardiaque et à sa forme ; le 1/f cardiaque demande des regroupements ou la
  session entière.
- **Le couplage cerveau-cœur sous émotion** est rapporté par le groupe de Pise-Milan, sans réplication
  indépendante :
  - Candia-Rivera 2022 : le cœur précède la réponse corticale, et ce lien suit l'arousal ;
  - Catrambone 2026 : le lien cœur → EEG apériodique est renforcé sous vidéo émotionnelle (résumé seul).
- **Les pièges dominants** : le champ électrique du cœur dans l'EEG, le muscle, les yeux, la respiration, et
  le contenu de la vidéo partagé par tous les spectateurs.
- **Prédire l'arousal noté chez des personnes jamais vues** donne un score proche du hasard dans la
  littérature rigoureuse.
- **HABS** n'a rien publié dans ce champ, à notre connaissance (section 8).

## 1. Question et définitions

| Terme | Sens retenu | Risque |
|---|---|---|
| Arousal | Note donnée après la vidéo, de 1 à 9, du calme à l'excitation | Résume surtout le pic et la fin (section 6) |
| Apériodique EEG | Spectre en 1/f^χ : exposant χ, offset | Dépend de la bande d'ajustement |
| Apériodique cardiaque | (a) échelle de la série RR (DFA, pente spectrale) ; (b) pente spectrale de l'onde ECG | Deux objets différents ; (b) sert au contrôle d'artefact |
| Conjoint | Covariation intra-personne, ou prédiction et sens d'un organe vers l'autre | Notre H3 vise la covariation ; `coupling.py`, la prédiction |

**Convention de signe** : χ est positif. Un χ plus élevé donne un spectre plus raide.

## 2. L'exposant EEG

### 2.1 La mesure

- **Stabilité.** L'exposant est stable sur plusieurs minutes : ICC de 0,64 à 0,73 sur 5 min
  ([McKeown 2024, partiel](https://pmc.ncbi.nlm.nih.gov/articles/PMC10793580/)). Personne ne l'a validé sur
  un essai isolé.
  - Les régressions sans pic atteignent une fidélité de 0,90 avec 30 à 40 époques de 1 s au repos
    ([Kałamała 2026, partiel](https://pmc.ncbi.nlm.nih.gov/articles/PMC13000880/)).
  - Notre estimation à 10 s, par Spearman-Brown, est d'environ 0,7. C'est un ordre de grandeur, pas un
    résultat publié.
- **La bande change le résultat.** Un exemple de Gerster et al. donne, selon la borne haute, des exposants
  de 1,97 à 0,70 ([Gerster 2022, partiel](https://pmc.ncbi.nlm.nih.gov/articles/PMC9588478)). Notre réglage
  (régression censurée de 3 à 30 Hz, sans 7 à 14 Hz) a été choisi à l'aveugle des notes.
- **La lecture « équilibre excitation/inhibition » reste contestée** :
  - [Gao 2017, partiel](https://inc.ucsd.edu/publications/Gao-NeuroImage2017.pdf) la limite à 30-70 Hz ;
  - [Salvatore 2024, résumé](https://doi.org/10.1152/jn.00445.2023) et
    [Chakravarty 2025, partiel](https://pmc.ncbi.nlm.nih.gov/articles/PMC12795805/) la contredisent ;
  - le lien « éveil, donc spectre plus plat » tient surtout entre états extrêmes : propofol, à 30-45 Hz
    ([Lendner 2020, partiel](https://pmc.ncbi.nlm.nih.gov/articles/PMC7394547/)).

### 2.2 L'exposant et l'émotion

| Étude | Lecture | N | Stimulus | Résultat (convention χ > 0) |
|---|---|---|---|---|
| [Borah et al. 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12319808/) | Texte, en grande partie | 28 | DEAP, clips de 60 s, note de 1 à 9 | **Plus raide** avec l'arousal : β = +0,016 par point, p = 0,049 ; central β = +0,035, p < 0,001 ; aucun effet de la valence |
| [Deodato et al. 2025](https://pubmed.ncbi.nlm.nih.gov/40665720/) | Résumé | 36 | Repos après un clip de peur ou neutre | **Plus plat** après la peur |
| [Park et al. 2026](https://www.medrxiv.org/content/10.64898/2026.06.02.26354146v1.full) | Préprint, partiel | 31, intracrânien | Clips de 20 à 50 s | **Plus plat** selon la région ; non significatif au scalp. Attention : son χ est signé négativement |
| [Fan et al. 2026](https://academic.oup.com/cercor/article/36/1/bhaf335/8415985) | Partiel | 120 | Images, 0-1 s | Images négatives : spectre **plus raide**, d = 0,01 |
| [Kałamała et al. 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC12235562/) | Partiel | 43 | Images | **Plus raide** à 0-500 ms, **plus plat** à 1 000-1 500 ms |
| [Waschke et al. 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC8585481) | Résumé | | Attention dirigée vers une modalité | L'attention **aplatit** le spectre |

**Lecture.** La vigilance, l'attention et l'état qui suit la peur aplatissent le spectre. L'arousal noté
pendant une vidéo (Borah) le raidit. Borah propose un mécanisme thalamique, issu d'une simulation et non
testé directement. Trois explications plus prudentes restent ouvertes :

- la bande d'ajustement n'est pas la même d'une étude à l'autre ;
- la réponse évoquée par le stimulus fait tourner le spectre aux basses fréquences ;
- le muscle aplatit le spectre au-dessus de 30 Hz.

## 3. Le cœur : ce qui est mesurable sur 10 s

| Mesure | Durée minimale publiée | Sur 10 s ? |
|---|---|---|
| Fréquence cardiaque | 10 s ([Shaffer 2017, partiel](https://www.frontiersin.org/articles/10.3389/fpubh.2017.00258/full)) | Oui |
| RMSSD | 30 à 60 s ; à 10 s, r = 0,85 avec la mesure longue ([Munoz 2015, texte](https://pmc.ncbi.nlm.nih.gov/articles/PMC4586373)) | Avec réserves |
| DFA alpha1 | 120 s à 1 500 battements ([Chou 2021, texte](https://pmc.ncbi.nlm.nih.gov/articles/PMC8472063)) | Non |
| Pente spectrale β de la série RR | Jusqu'à 24 h | Non |
| Indices autonomes résolus en temps | 15 s ([Candia-Rivera 2025, texte](https://pmc.ncbi.nlm.nih.gov/articles/PMC11732425)) | Non, sauf agrégés |

- **Une simulation de ce travail** donne un écart-type d'alpha1 de 0,52 à 14 battements, alors qu'un blocage
  vagal ne le déplace que de 0,4 à 0,5.
- **Le sens d'alpha1 n'identifie pas le mécanisme** : l'atropine, l'exercice et la respiration lente le
  déplacent tous ([Hautala 2003, résumé](https://europepmc.org/article/MED/12914561) ;
  [Penttilä 2003, résumé](https://europepmc.org/article/MED/14690492)).
- **Le 1/f cardiaque se dégrade quand une branche autonome est supprimée**
  ([Struzik 2004, texte](https://arxiv.org/pdf/q-bio/0410001)), mais aucune étude ne le relie à l'arousal
  émotionnel.

## 4. Le couplage cerveau-cœur

### 4.1 Pendant l'émotion

| Étude | Lecture | N | Stimulus | Méthode | Résultat |
|---|---|---|---|---|---|
| [Candia-Rivera et al. 2022, PNAS](https://pmc.ncbi.nlm.nih.gov/articles/PMC9173754) | Partiel | 32 + 27 (résumé : 62) | Clips vidéo, arousal noté | Modèle de génération de données synthétiques (SDG), fenêtres de 15 s | Le cœur change d'abord ; le flux cœur → cerveau suit l'arousal dans DEAP, pas dans MAHNOB. Maximum à 15-20 s |
| [Catrambone et al. 2026, IEEE TBME](https://pubmed.ncbi.nlm.nih.gov/42636116/) | Résumé | 27 | Repos, posture, vidéo émotionnelle | Causalité cœur → EEG apériodique | Flux cœur → apériodique dominant, renforcé sous émotion ; pas de lien avec des notes |
| [Catrambone et al. 2025, EMBC](https://pubmed.ncbi.nlm.nih.gov/41336326/) | Résumé | 20 | Repos | Exposants 1/f de l'EEG et de la période cardiaque | Couplage significatif ; source apériodique commune supposée |
| [Fourcade et al. 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11579222/) | Passages | 29 | Réalité virtuelle | Potentiel évoqué cardiaque, HF-HRV, modèle directionnel | Flux prévu non confirmé |
| [Kawashima et al. 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC10906897/) | Passages | 15 | Musique, 3 min | Corrélations partielles | Alpha corrélé à nHF et à l'arousal (alpha non séparé du 1/f) |
| [Coll et al. 2021](https://eprints.whiterose.ac.uk/169093/), méta-analyse | Résumé | 45 études | Divers | Potentiel évoqué cardiaque (HEP) | Effets moyens à grands de l'attention et de l'arousal, 200 à 600 ms, fronto-central ; protocoles non standardisés |

Le « causal » de ces études désigne une précédence dans un modèle dirigé, sans intervention. Les délais
de Candia-Rivera (15 à 30 s) dépassent une vidéo de 10 s.

### 4.2 Les métriques

| Famille | Mesure | Sens | Ce qu'il faut | Sur nos essais de 10 s ? |
|---|---|---|---|---|
| **Couplage entre essais** (notre `coupling.py`) | R² hors échantillon d'un organe prédit par l'autre, d'un essai à l'autre | « prédit », pas « cause » | Une valeur par essai et par organe | Oui (fait) |
| **Potentiel évoqué cardiaque (HEP)** | Réponse EEG moyennée après chaque onde R | Cœur → cerveau | Battements (déjà stockés) et EEG | Oui : environ 10 battements par essai (fait, `hep.py`) |
| **Modèle SDG** (Candia-Rivera, Catrambone) | Coefficients cœur → cerveau (sympathique, vagal) et cerveau → cœur, seconde par seconde | Les deux | Puissance EEG et intervalles RR continus | Oui, en agrégeant par essai, avec des fenêtres de 15 s qui débordent de la vidéo (fait, `sdg.py`) |
| **Causalité de Granger** | Gain de prédiction par le passé de l'autre série | Les deux | Séries régulières et longues | Limitée (environ 10 RR) |
| **Entropie de transfert, décomposition de l'information (PID)** | Information transmise, non linéaire | Les deux | Séries longues, sensibles à la longueur | Non ; possible sur la session |
| **Coefficient d'information maximale (MIC)** | Dépendance quelconque | Aucun | Deux séries | Oui, sans sens |
| **Couplage des exposants 1/f** | Covariation des exposants EEG et cardiaque | Aucun | Des minutes de signal | Non par essai ; oui par session ou par bloc (fait, `exponents.py`) |

Les sources de ce tableau :
- les revues « Measures and Models of Brain-Heart Interactions » et
  [« Translational perspectives on brain-heart interplay », 2026](https://www.sciencedirect.com/science/article/pii/S0010482526000831) ;
- [Pernice et al. 2022](https://iris.unipa.it/retrieve/5d89010b-c136-4c2b-a2b3-5f0b5209fde0/2022_Pernice_JNeurEng_postprint.pdf),
  qui compare la causalité de Granger et la PID (résumé) ;
- [Catrambone et al. 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC8543048/), sur le MIC.

Ce que la lecture du code publié du modèle SDG
([PSV-SDG, Candia-Rivera 2023](https://github.com/diegocandiar/brain_heart_psv_sdg), MethodsX) apprend :
- la régression cœur → cerveau, un modèle ARX(1,1,1), n'a pas de constante : son coefficient reflète en
  partie le rapport des niveaux de la puissance EEG et de l'indice cardiaque, pas seulement leur
  covariation dans le temps ;
- le sens cerveau → cœur est le rapport d'un coefficient cardiaque à la puissance EEG moyenne : il dépend
  directement du niveau de la puissance, donc aussi du muscle dans les bandes hautes ;
- un effet d'une condition sur ces coefficients peut donc venir d'un simple changement de puissance EEG. Un
  témoin où la série cardiaque est décalée dans le temps garde ce niveau et casse l'alignement : c'est la
  comparaison qui isole le couplage ;
- le code est sous licence GPL, et la fonction de nettoyage qu'il appelle n'est pas publiée.

## 5. Les pièges

| Piège | Ce que dit la littérature | Ce que nous faisons |
|---|---|---|
| **Champ électrique du cœur** dans l'EEG | Il contribue fortement à la pente apériodique, jusqu'à expliquer une part de l'effet de l'âge ([Schmidt et al. 2025, eLife, texte](https://elifesciences.org/articles/100605)). Un autre travail le limite à l'offset ([Tröndle et Langer 2026, préprint, résumé](https://www.ant-neuro.com/blog/publication-7/the-impact-of-non-neural-sources-on-aperiodic-eeg-activity-2614)) | Soustraction d'un modèle de battement, sessions nettoyées, fuite par session (H2, `counter.py`, `coupling.py`) |
| **Muscle** | Visible dès 8-12 Hz à 15 % de contraction ([Goncharova 2003, texte](https://www.neurotechcenter.org/sites/default/files/misc/EMG%20contamination%20of%20EEG%20spectral%20and%20topographical%20characteristics.pdf)) ; il aplatit le spectre. Aucune étude cerveau-cœur sur l'émotion trouvée ne le contrôle | EMG en covariable ; `coupling.py` le retire des deux côtés |
| **Yeux** | Les artefacts oculaires augmentent l'exposant ; le prétraitement courant ne les retire qu'en partie (Tröndle et Langer 2026). L'ICA laisse des résidus en vision libre ([Dimigen 2020](https://www.biorxiv.org/content/10.1101/446955v1.full-text)) | Clignements et saccades par essai (`extras.py`) |
| **Respiration** | La pente apériodique est calée sur la phase respiratoire ([Kluger et al. 2023, Nat. Commun.](https://www.nature.com/articles/s41467-023-40250-9.pdf)), qui module aussi le cœur | `respiration.py` (H1 à H3) |
| **Contenu partagé** | La vidéo entraîne l'EEG et le cœur de tous les spectateurs ([Madsen et Parra 2022, texte](https://pmc.ncbi.nlm.nih.gov/articles/PMC9802497)) | Effet fixe vidéo ; témoin « même vidéo, autre personne » |
| **Référence EEG** | Les références laplacienne et Cz biaisent la mesure cerveau-cœur ([2021, résumé](https://zenodo.org/records/5036247/files/1-s2.0-S0165027021002041-main.pdf)) | Référence moyenne (PREPROCESSED) |
| **Substituts** | Le décalage circulaire et la randomisation de phase peuvent donner jusqu'à 100 % de faux positifs ([Harris, préprint](https://storage.prod.researchhub.com/uploads/papers/2025/11/22/2020_44uWnQ5.11.29.402719v3.full.pdf)) | Permutations entre personnes |
| **Longueur des séries** | L'entropie de transfert et le 1/f cardiaque demandent des minutes | Rester au niveau de l'essai, ou passer à la session |

## 6. Les limites de nos résultats, vues par la littérature

- **La note est donnée après la vidéo.**
  - Une note après coup résume surtout le pic et la fin
    ([Fredrickson et Kahneman 1993](https://bear.warrington.ufl.edu/brenner/mar7588/Papers/fredr-kahneman-jpsp1993.pdf)).
  - Pour l'arousal, l'écart avec une note continue semble faible, mais la seule comparaison trouvée ne
    porte que sur 20 personnes ([Warsinke et Kojić 2024, préprint](https://arxiv.org/html/2404.16487v2)).
  - L'attention est une explication concurrente, dont le sens sur l'exposant n'est pas fixé.
- **La cohérence entre ressenti et physiologie est modeste**, même avec des notes continues
  ([Mauss et al. 2005](https://pubmed.ncbi.nlm.nih.gov/15982083/)). Un petit effet intra-personne est donc
  attendu.
- **Les effets classiques de la pupille et de la peau** sont des effets entre stimuli, que notre effet fixe
  vidéo retire. Sans les vidéos, la pupille ne peut pas être corrigée de la luminance
  ([Pansara et al. 2025, préprint](https://arxiv.org/abs/2504.13886)).
- **Un petit effet tout juste significatif est probablement surestimé** (erreurs de type M et S,
  [Gelman et Carlin 2014](https://sites.stat.columbia.edu/gelman/research/published/PPS551642_REV2.pdf)).
  Le corriger de la faible fiabilité de l'exposant donne une borne haute, pas une estimation.
- **Nombre de tests.** Les analyses exploratoires doivent être étiquetées, comptées et toutes rapportées
  ([Nosek et al. 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC5856500)). La correction se fait par famille,
  c'est-à-dire par hypothèse ([Rubin 2017](https://philarchive.org/archive/RUBDPV)).

## 7. Prédire l'arousal noté : ce qu'on peut attendre

- **Les scores élevés publiés viennent surtout du découpage des données.** Sur DEAP, 87 % de 101 articles
  ont au moins un défaut de méthode, qui peut gonfler l'exactitude jusqu'à 46 points
  ([Khan et al. 2025, préprint](https://arxiv.org/abs/2508.02417)).
- **Évalué entre personnes, le décodage de l'arousal est proche du hasard.**
  - Sur DEAP, quatre réseaux font de 53 à 57 %, contre 59 % pour la réponse triviale
    ([Kukhilava et al. 2025](https://arxiv.org/html/2505.18175v1)).
  - Moreno-Alcayde et al. 2024 confirment cette difficulté
    ([PMC10769959](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10769959/)).
- **Les fuites à fermer** se produisent entre essais d'une même vidéo, entre sessions d'une même personne,
  et entre vidéos identiques vues par des personnes différentes.
- **Un score proche du hasard, bien établi, se publie.** Un score élevé serait d'abord un signe de fuite.

## 8. HABS a-t-il déjà publié dans ce champ ?

Une recherche du 12 novembre 2026 (site du hackathon, fiche Hugging Face, moteurs de recherche) n'a trouvé
**aucune publication de HABS**, ni sur le couplage cerveau-cœur, ni sur l'EEG.

- La fiche du jeu de données (`HABSteam/multimodal-eeg-emotion`) dit seulement qu'il a été collecté et
  publié par HABS (Human Augmented Brain Systems, SASU, Paris), sans auteur ni article. L'ECG n'y figure que
  comme un signal enregistré.
- Le site du hackathon mentionne une « équipe scientifique HABS » qui encadre les équipes, sans publication.
- **Conséquence.** L'analyse du couplage cerveau-cœur sur ces données semble nouvelle, ce qui compte pour le
  critère « impact sur HABS ».
- **À faire.** Demander à l'équipe scientifique si des analyses internes existent, et comment citer le jeu
  de données.

## 9. Ce qui reste ouvert, et ce que nous en faisons

Tout ce qui suit le lancement unique de confirmation est exploratoire.

Les quatre métriques retenues sont codées et lancées (12 novembre 2026). Leurs résultats sont dans les
fichiers de `out/confirmation/`, pas dans ce document.

1. **Le couplage entre essais** (`coupling.py`) est la mesure de base. On rapporte la version sans EMG comme
   résultat principal.
2. **Le potentiel évoqué cardiaque par essai** (`hep.py`), sens cœur → cerveau : amplitude fronto-centrale
   entre 250 et 600 ms contre l'arousal noté, avec des battements tirés au hasard, l'onde T de l'ECG et la
   fréquence cardiaque comme témoins, et l'EMG en covariable.
3. **Le modèle SDG** (`sdg.py`), les deux sens : coefficients agrégés par essai, comparés à la même série
   cardiaque décalée d'au moins 60 s (voir 4.2). Il réplique la méthode de Candia-Rivera 2022 sur environ
   250 participants, contre 62.
4. **Le couplage des exposants 1/f de l'EEG et du cœur** (`exponents.py`), par session, d'un jour à l'autre
   et par bloc de 3 minutes, jamais par essai.
5. **Reste à faire** : la réplication sur FACED (Chen et al. 2023), et la mise en commun de ces quatre
   mesures dans l'article, avec le compte de tous les tests (`multiplicity.py`).
6. **Lacunes que nos données peuvent combler** :
   - réplication de Borah hors de DEAP, à grande échelle ;
   - exposant et signaux du corps dans un même modèle ;
   - couplage cerveau-cœur contrôlé pour le muscle ;
   - réplication hors du groupe de Pise-Milan.

## 10. La littérature qui a guidé le modèle multimodal

Du 12 au 24 novembre, chaque piste du modèle multimodal a été cherchée dans la littérature avant d'être
testée. Le texte complet de ces recherches (les anciennes parties 10 à 17, avec leurs sources et leur
niveau de lecture) est dans `analysis/archive/journal/ETAT_DE_L_ART_MODELE_DETAIL.md` ; les résultats des tests sont
dans `docs/RESULTATS.md`, section 8.

| Piste | Ce que dit la littérature | Résultat chez nous |
|---|---|---|
| Aligner le cerveau et le corps sans note, comme CLIP | faisable ; mesure le couplage plus qu'elle n'améliore la prédiction ; scores modestes sur des personnes jamais vues | la base du modèle livré |
| Plus de données pour l'alignement | BBBD ouvert ; MPED et MAHNOB-HCI sous contrat ; Pavlov et al. 2022 (EEG et ECG) | seuls nos propres enregistrements d'exploration aident (+0,012) |
| Aligner les personnes sur la même vidéo, apprendre l'ordre des notes, objectif par modalité, abandon de modalité | méthodes établies entre personnes, gains attendus petits | aucun gain confirmé ; l'ordre des notes livré par décision |
| Encodeurs pré-entraînés et leur réentraînement (tête d'abord, LoRA) | le réentraînement aide surtout sur des tâches longues et riches en canaux | figés, HuBERT-ECG et Mantis font le membre « corps » du modèle livré ; les réentraîner n'aide pas |
| Recette d'entraînement : boucle interne, faux négatifs, perte sigmoïde, montée puis cosinus | choisir chaque réglage sans toucher aux personnes de test | aucun gain |
| Combiner les modèles | avec des modèles faibles et corrélés, la moyenne simple bat les poids appris (« puzzle de la combinaison ») | la moyenne simple reste livrée |
| La note elle-même : pondérer les essais loin de la médiane, réponse rapide de la peau, cibles auxiliaires | pistes peu coûteuses, propres à une cible coupée à la médiane | aucun gain établi ; les poids des essais livrés par décision |
| JEPA : prédire un signal à partir des autres, sans négatifs | gagne avec des centaines de milliers d'exemples ; rien ne montre qu'elle bat le contrastif à notre échelle | rien, comme attendu |

Deux leçons valent pour la suite. Sur des personnes jamais vues, l'arousal prédit depuis l'ECG et la
conductance reste entre 56 et 62 % (revue de fin 2023, arXiv 2312.16036) : quelques points de gain sont
déjà un bon résultat. Et chaque test de plus sur les mêmes essais affaiblit la lecture des précédents :
un écart de moins d'un point ne se lit pas seul.

## 11. Nos deux analyses du 25 novembre face à la littérature

Recherche ciblée le 25/11, lue sur résumés et notices (niveau « résumé »), pas sur textes complets.

**La physiologie d'une foule note la vidéo** (`crowd.py`). L'idée a des précédents, sous le nom de
*neuroforecasting* :

| Étude | Ce qu'elle montre | Ce que nous ajoutons |
|---|---|---|
| [Dmochowski et al. 2014, *Nat. Commun.*](https://pmc.ncbi.nlm.nih.gov/articles/PMC4124862) | La fiabilité de l'EEG de 16 spectateurs prédit l'audience d'émissions (r = 0,60) et l'activité Twitter | Une note d'intensité ressentie, pas une audience |
| [Pérez et al. 2021, *Cell Reports*](https://pubmed.ncbi.nlm.nih.gov/34525363/) | La fréquence cardiaque se synchronise entre auditeurs d'un récit, selon l'attention | Le cœur avec l'EEG, la peau et la respiration |
| [So, Li et Lau 2021, *PLoS ONE*](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7904173/) | La synchronie de la variabilité cardiaque de 21 spectateurs repère les passages engageants | La courbe : combien de corps pour une note |
| [Hammond et al. 2023, *Cogn. Res.*](https://link.springer.com/10.1186/s41235-023-00475-0) | La synchronie cardiaque suit l'engagement déclaré ; la conductance de la peau, non | — |

Ce qui semble nouveau chez nous : la courbe N → r face à des notes humaines tenues à part, et le chiffre
« 20 à 30 corps pour une note ». Ces études mesurent une synchronie entre spectateurs ; nous moyennons la
sortie d'un modèle entraîné sur d'autres personnes.

**Le co-mouvement cerveau-cœur et la part de la personne** (`coupling_personal.py`). Aucune étude trouvée
ne teste si le couplage cerveau-cœur, essai par essai, porte l'écart d'une personne au consensus.

- [Candia-Rivera et al. 2022, *PNAS*](https://pmc.ncbi.nlm.nih.gov/articles/PMC9173754) : le flux cœur →
  cerveau suit l'arousal, mais sur la note brute, sans séparer la part du clip de celle de la personne.
- [Braun et al. 2025, *J. Neurosci.*](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11996350/) : au repos,
  l'arousal ressenti varie au sein des personnes et n'est lié ni au rythme cardiaque ni à sa variabilité.
  Seul le potentiel évoqué cardiaque frontal le suit. Notre nul va dans le même sens côté cœur ; notre HEP
  ne suit pas l'arousal (section 6 de `RESULTATS.md`).

Notre nul se lit donc comme une première réponse à une question non posée, avec la limite de la fidélité
de l'exposant par essai.

## 12. D'où vient la part de la personne ? Ce que dit la littérature

Recherche ciblée le 25/11, lue sur résumés et notices. Elle appuie la perspective du README et du fil
rouge : la part de la personne serait la trace de son histoire. **C'est une hypothèse : nos données ne la
testent pas.**

**1. La théorie : l'émotion est une prédiction apprise.**
- [Seth 2013, *Trends Cogn. Sci.*](https://pubmed.ncbi.nlm.nih.gov/23663284/) : l'émotion naît d'une
  inférence sur les causes des signaux du corps, à partir d'un modèle interne (inférence intéroceptive).
- [Barrett 2017, *SCAN*](https://pmc.ncbi.nlm.nih.gov/articles/PMC5390700) : le cerveau construit chaque
  émotion en prédisant à partir de l'expérience passée (émotion construite, inférence active).
- Conséquence : deux personnes devant le même clip prédisent différemment, selon leur vécu. C'est la
  définition même de notre part personnelle.

**2. Le même stimulus, des réponses différentes selon la personne.**

| Étude | Ce qu'elle montre | Lien avec nous |
|---|---|---|
| [Vessel et al. 2018, *Cognition*](https://pure.mpg.de/pubman/item/item_2604469_2) | Le goût est partagé pour les visages et les paysages, individuel pour l'architecture et l'art | La part du clip et la part de la personne varient selon le contenu |
| [Finn et al. 2018, *Nat. Commun.*](https://pmc.ncbi.nlm.nih.gov/articles/PMC5966466) | Un trait (la paranoïa) change la réponse cérébrale au même récit, dans les régions de la théorie de l'esprit | L'écart personnel passe par des réseaux précis, pas par une mesure globale |
| [Dudzik et al. 2020, ICMI](https://research.tudelft.nl/files/116908207/3382507.3418814.pdf) et [Dudzik 2020, UMAP](https://research.tudelft.nl/en/publications/investigating-the-influence-of-personal-memories-on-video-induced) | Les souvenirs personnels renforcent l'émotion d'une vidéo ; les connaître améliore sa prédiction | L'appui le plus direct : l'histoire de la personne prédit sa réponse au clip |

**3. Côté corps : chacun a sa propre manière de réagir.**
- [Barrett et al. 2004, *JPSP*](https://pmc.ncbi.nlm.nih.gov/articles/1224728) : les personnes qui
  perçoivent mieux leur cœur mettent plus l'accent sur l'arousal dans leurs notes. La façon même de noter
  l'arousal dépend donc de la personne.
- Lacey (stéréotypie de réponse individuelle, [mémoire NAS](https://nap.nationalacademies.org/read/11807/chapter/13))
  et [Hoemann et al. 2020, *Sci. Rep.*](https://pmc.ncbi.nlm.nih.gov/articles/PMC7385108) : le profil
  physiologique d'une émotion varie d'une personne et d'une situation à l'autre.
- Conséquence pour un modèle entraîné sur d'autres personnes : il apprend ce qui est commun à tous, donc la
  part du clip. Le lien propre à chacun entre corps et ressenti se moyenne et disparaît.

**Ce qu'il faudrait mesurer** pour tester l'hypothèse : des traits (questionnaires), l'intéroception (tâche
de détection du battement cardiaque), et, pour chaque clip, sa familiarité et les souvenirs qu'il évoque.
HABS n'a que l'âge et le genre. Limite rappelée : la moitié de la part personnelle est du bruit de
notation (`analysis/ceiling.py`).

## Références principales

Les autres sources sont liées dans le texte, avec leur niveau de lecture.

- Borah, Pathak, Banerjee (2025). *Imaging Neuroscience* 3, imag_a_00451.
  [PMC12319808](https://pmc.ncbi.nlm.nih.gov/articles/PMC12319808/)
- Candia-Rivera, Catrambone, Thayer, Gentili, Valenza (2022). *PNAS* 119(21), e2119599119.
  doi:10.1073/pnas.2119599119
- Catrambone et al. (2026). *IEEE TBME*. [PubMed 42636116](https://pubmed.ncbi.nlm.nih.gov/42636116/) (résumé)
- Catrambone, Cairo, Bari, Singh, Porta, Valenza (2025). IEEE EMBC.
  [PubMed 41336326](https://pubmed.ncbi.nlm.nih.gov/41336326/) (résumé)
- Coll, Hobson, Bird, Murphy (2021). *Neurosci. Biobehav. Rev.* 122, 190-200.
  doi:10.1016/j.neubiorev.2020.12.012
- Schmidt et al. (2025). *eLife* 13, RP100605. [Article](https://elifesciences.org/articles/100605)
- Kluger et al. (2023). *Nat. Commun.* doi:10.1038/s41467-023-40250-9
- Gerster et al. (2022). *Neuroinformatics* 20(4), 991-1012.
- Struzik et al. (2004). *Phys. Rev. E* 70(5), 050901.
- Deodato, Melcher, Vuilleumier (2025). *Psychophysiology* 62(7), e70103.
- Park et al. (2026). medRxiv (préprint).
- Fourcade et al. (2024). *Psychophysiology* 61(12), e14696.
- Kawashima, Shiratori, Amano (2024). *PLoS ONE* 19(3), e0298961.
- Iimuro et al. (2026). Poster FENS Forum (résumé de congrès).
- Chen et al. (2023). FACED. *Scientific Data* 10, 740. doi:10.1038/s41597-023-02650-w ; Synapse syn50614194.
- Thapa et al. (2024). SleepFM. arXiv:2405.17766 (résumé).
- Liang et al. (2023). FactorCL. NeurIPS. arXiv:2306.05268 (résumé).
- Cheng, Goh, Dogrusoz, Tuzel, Azemi (2020). arXiv:2007.04871 (extrait).
- Khan et al. (2025). arXiv:2508.02417 (résumé, préprint).
- Cui et al. (2025). PhysioSync. arXiv:2504.17163 (partiel, préprint).
- Shen et al. (2023). CLISA. *IEEE Trans. Affective Computing* 14(3). arXiv:2109.09559 (résumé).
- Madsen, Parra (2022). *PNAS Nexus*. [PMC9802497](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9802497/) (résumé).
- Dufumier et al. (2025). CoMM. ICLR. arXiv:2409.07402 (résumé).
- Yannakakis, Cowie, Busso (2017). The ordinal nature of emotions. ACII (résumé).
- Martínez, Yannakakis, Hallam (2014). *IEEE Trans. Affective Computing* (résumé).
- Sarkar, Etemad (2022). *IEEE Trans. Affective Computing* 13(3), 1541-1554. arXiv:2002.03898 (résumé).
- Madsen, Kuppa, Parra (2025). BBBD. bioRxiv. doi:10.1101/2025.04.29.651259 ; Zenodo
  doi:10.5281/zenodo.19241964 (page du dépôt).
- Song, Zheng, Lu et al. (2019). MPED. *IEEE Access* 7, 12177-12191 (page du dépôt).
- Miranda-Correa, Abadi, Sebe, Patras (2021). AMIGOS. *IEEE Trans. Affective Computing* 12(2), 479-493.
- Pavlov, Kasanov, Kosachenko, Kotyusov, Busch (2022). *Scientific Data*. doi:10.1038/s41597-022-01414-2.
- Kumar, Raghunathan, Jones, Ma, Liang (2022). LP-FT. ICLR. arXiv:2202.10054 (résumé).
- Lee, Chen, Tajwar et al. (2023). Surgical fine-tuning. ICLR. arXiv:2210.11466 (extrait).
- Wortsman et al. (2022). WiSE-FT. CVPR. arXiv:2109.01903 (extrait).
- Goyal, Kumar, Garg, Kolter, Raghunathan (2023). FLYP. CVPR. arXiv:2212.00638 (résumé).
- Lee et al. (2025). Are large brainwave foundation models capable yet? ICML. arXiv:2507.01196 (résumé).
- Kommineni, Zhou, Avramidis, Feng, Narayanan (2026). arXiv:2605.28563 (résumé).
- Mousavi et al. (2026). CogAdapt. arXiv:2605.22774 (résumé, préprint).
- Coppola et al. (2024). HuBERT-ECG. medRxiv. doi:10.1101/2024.11.14.24317328 ; poids
  `Edoardo-BS/hubert-ecg-base` (CC BY-NC 4.0 ; fiche du modèle).
- Del Pup et al. (2025). arXiv:2505.13021 (résumé, préprint).
- Cawley, Talbot (2010). *JMLR* 11, 2079-2107 (résumé).
- Bouthillier et al. (2021). Accounting for variance in machine learning benchmarks. MLSys. arXiv:2103.03098 (résumé).
- Morin, Willetts (2020). Non-determinism in TensorFlow ResNets. arXiv:2001.11396 (résumé).
- Zhai, Mustafa, Kolesnikov, Beyer (2023). SigLIP. ICCV. arXiv:2303.15343 (résumé).
- Kostas, Aroca-Ouellette, Rudzicz (2021). BENDR. arXiv:2101.12037 (extrait).
- Li et al. (2022). Benchmarking domain generalization on EEG-based emotion recognition. arXiv:2204.09016 (résumé).
- Jeu de données : [HABSteam/multimodal-eeg-emotion](https://huggingface.co/datasets/HABSteam/multimodal-eeg-emotion) ;
  [hackathon.habs.ai](https://hackathon.habs.ai/).

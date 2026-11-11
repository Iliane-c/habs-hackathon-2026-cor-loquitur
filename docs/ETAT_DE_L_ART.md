# État de l'art : arousal et dynamique apériodique du cerveau et du cœur

*Cor Loquitur — 7 novembre 2026, complété le 11 novembre 2026. Recherches non systématiques ; chaque source indique son niveau de lecture.*

Ce document réunit trois parties : l'état de l'art initial (ci-dessous), les pistes après H1-H3 (partie 2) et l'état de l'art ciblé sur l'exposant EEG, l'arousal noté et les signaux du corps (partie 3).

## Synthèse

**Aucune étude lue ne démontre encore un changement conjoint et robuste, lié à l'arousal.** Une seule étude directe inclut l'émotion : [Catrambone et al. 2026](https://pubmed.ncbi.nlm.nih.gov/42636116/), IEEE TBME, lue en résumé seul. Sur 27 adultes, elle rapporte une causalité cœur→EEG apériodique renforcée sous vidéo émotionnelle. Son résumé décrit des comparaisons de conditions, pas un lien avec des notes d'arousal.

Côté cerveau, le sens de l'effet n'est pas établi. Côté cœur, aucune source ouverte ne valide une mesure d'échelle sur 14 battements, soit 10 s. Le danger principal est l'artefact cardiaque, car nos données PREPROCESSED ne rejettent pas les composantes cardiaques.

**Recommandation.** Présenter le projet comme un test de Catrambone 2026, jamais comme une première. Par essai : exposant EEG, fréquence cardiaque, pente de l'ECG en covariable. Par condition regroupée : DFA alpha1, en analyse secondaire. Par session : alpha1 et alpha2. Ces conclusions reposent sur des recherches non systématiques, arrêtées au 7 novembre 2026.

## Question et définitions

**La question contient trois termes ambigus, et chaque sens appelle un test différent.**

| Terme | Sens | Risque |
|---|---|---|
| Arousal | Note rétrospective de 1 à 9, du calme à l'excitation, une par vidéo | Pas défini par les sources comme une « intensité émotionnelle » |
| Apériodique EEG | Spectre en 1/f^χ : exposant χ, offset, parfois coude | Dépend de la bande d'ajustement |
| Apériodique cardiaque | (a) échelle de la série RR ; (b) pente spectrale de l'onde ECG | Deux objets ; (b) sert au contrôle d'artefact |
| Conjoint | Même sens, covariation intra-personne ou causalité dirigée | Catrambone 2026 vise le troisième sens |

**Signe.** Ici, χ est positif. Un χ plus élevé donne un spectre **plus raide**, un χ plus bas un spectre **plus plat**.

**Statut des sources.** « Texte » : texte lu, parfois via un outil de synthèse. « Partiel » : une partie lue. « Résumé » : résumé seul. « Extrait » : texte de moteur de recherche. « Préprint » : sans relecture par les pairs.

## EEG apériodique : mesures et mécanismes

**L'exposant est stable sur plusieurs minutes, non validé sur un essai isolé, et il ne mesure pas directement l'équilibre excitation/inhibition.**

| Méthode | Besoin en données | Limite | Source |
|---|---|---|---|
| FOOOF/specparam | Avec au moins 1 pic : plus de 60 époques de 1 s, repos | Ajouter des pics réduit la fidélité | [Kałamała 2026, partiel](https://pmc.ncbi.nlm.nih.gov/articles/PMC13000880/) |
| Régressions sans pics, dont censurée (6-16 Hz exclus) | Fidélité de 0,90 à environ 30-40 époques de 1 s, repos | Validité non testée directement | Idem |
| IRASA | Non testée par Kałamała | Garder h_max minimal | [Gerster 2022, partiel](https://pmc.ncbi.nlm.nih.gov/articles/PMC9588478) |
| SPRiNT | Une estimation couvre environ 3 s | Durée minimale non trouvée | [Wilson 2022, partiel](https://elifesciences.org/articles/77348) |

Sur des conditions de 5 min, l'ICC vaut 0,64 à 0,73 pour l'exposant et 0,81 à 0,85 pour l'offset ([McKeown 2024, partiel](https://pmc.ncbi.nlm.nih.gov/articles/PMC10793580/)). Aucune étude trouvée ne donne d'ICC par essai en tâche émotionnelle.

**Estimation de ce travail, pas un résultat publié.** Spearman-Brown appliqué à Kałamała donne environ 0,18-0,23 pour 1 s, 0,55 pour 5 s et 0,7 pour 10 s. Hypothèses : repos, stationnarité, époques indépendantes, régressions sans pics. C'est un ordre de grandeur.

La bande change le résultat. Dans un exemple de Gerster, FOOOF donne 1,97, 1,64, 1,17 et 0,70 pour des bornes hautes de 10, 50, 100 et 200 Hz. Nos notes décrivent cet exemple tantôt comme une simulation, tantôt comme un enregistrement.

La lecture excitation/inhibition reste contestée. [Gao 2017, partiel](https://inc.ucsd.edu/publications/Gao-NeuroImage2017.pdf) la limite à 30-70 Hz, avec ρ = 0,23. [Salvatore 2024, résumé](https://doi.org/10.1152/jn.00445.2023) et [Chakravarty 2025, partiel](https://pmc.ncbi.nlm.nih.gov/articles/PMC12795805/) la contredisent. Le lien « arousal, donc plus plat » tient surtout entre états très éloignés : −1,84 à −3,10 sous propofol, à 30-45 Hz ([Lendner 2020, partiel](https://pmc.ncbi.nlm.nih.gov/articles/PMC7394547/)).

## EEG apériodique et émotion

**Le sens de l'effet n'est pas établi, et aucune source ne montre d'effet apériodique au scalp sur un stimulus de 10 s.**

| Étude | Statut | N | Stimulus | Bande | Résultat |
|---|---|---|---|---|---|
| [Borah 2024](https://www.biorxiv.org/content/10.1101/2024.03.11.584477v1.full) | Préprint, texte | 32 | DEAP, 60 s | 4-40 Hz | Arousal élevé **plus raide** (+0,12, p = 3,3e-4) ; valence nulle |
| [Borah 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12319808/) | Revue, partiel | 32 moins 4 | Idem, modèle mixte | 4-40 Hz | **Plus raide**, marginal (p = 0,0487) ; offset global p = 0,1913 |
| [Deodato 2025](https://pubmed.ncbi.nlm.nih.gov/40665720/) | Revue, résumé | 36 | Repos après peur ou neutre | Non lue | **Plus plat** ; oscillations inchangées |
| [Park 2026](https://www.medrxiv.org/content/10.64898/2026.06.02.26354146v1.full) | Préprint, partiel | 31, intracrânien | Clips de 20-50 s, derniers contre premiers 10 s | 2-50 Hz | **Plus plat** selon région et valence ; scalp non significatif |
| [Fan 2026](https://academic.oup.com/cercor/article/36/1/bhaf335/8415985) | Revue, partiel | 120 | Images, 0-1 s | 3-40 Hz | Négatif **plus raide**, 1,50 contre 1,49 (d = 0,01) |
| [Kałamała 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC12235562/) | Revue, partiel | 43 | Images, 500 ms | 1,95-44,92 Hz | **Plus raide** à 0-500 ms, **plus plat** à 1000-1500 ms |
| [Lee 2026](https://pmc.ncbi.nlm.nih.gov/articles/PMC13486866/) | Revue, lecture non précisée | 144 | Stress aigu | Non notée | **Plus plat** |

**Piège de signe chez Park.** Le texte écrit « higher exponent (flatter slope) », car son χ est signé négativement. En convention positive, c'est une baisse d'exposant. Une lecture rapide ferait croire à un accord avec Borah, alors que le sens est opposé.

**Conflits.** Le résumé de Borah 2025 annonce une hausse de l'offset, que son résultat global ne soutient pas. Au niveau des clusters, la valence agit sur l'offset (β = 0,0450). Le résumé de Fan rapporte une activité apériodique plus élevée pour le positif, ce qui s'accorde mal avec ses Résultats. « Insensible à la valence » est donc exagéré.

Cette recherche propose six modérateurs possibles, non testés : moment, bande, ligne de base, construit, niveau d'enregistrement, état des yeux.

**Décodage.** Aucune étude trouvée ne compare exposant et puissance de bande pour décoder l'émotion. Seuls 30 des 54 résultats de la requête ont été examinés, donc l'absence n'est pas prouvée.

## Dynamique 1/f du cœur

**Aucune source ouverte ne soutient une mesure d'échelle cardiaque sur 14 battements.**

| Mesure | Durée minimale publiée | 10 s ? |
|---|---|---|
| Fréquence cardiaque | 10 s ([Shaffer 2017, partiel](https://www.frontiersin.org/articles/10.3389/fpubh.2017.00258/full)) | Oui |
| RMSSD | **Conflit** : 60 s (Shaffer), 30 s ([Baek 2015, résumé](https://europepmc.org/article/MED/25807067)) ; à 10 s, r = 0,853-0,862 ([Munoz 2015, texte](https://pmc.ncbi.nlm.nih.gov/articles/PMC4586373)) | Avec réserves |
| DFA alpha1 (4-16 battements) | **Conflit** : 120 s (Shaffer) ; 1 500 battements ([Chou 2021, texte](https://pmc.ncbi.nlm.nih.gov/articles/PMC8472063)) ; moyennes de groupe à 50 RR, ICC individuel 0,158 ([Peña 2009, résumé](https://europepmc.org/article/MED/19184157)) | Non |
| DFA alpha2 (16-64 battements) | 180 s (Shaffer) | Non |
| Pente β classique | 24 h ([Bigger 1996, résumé](https://europepmc.org/article/MED/8925583)) | Non |
| Indices autonomes résolus en temps | 15 s ; 5 s jugées insuffisantes ([Candia-Rivera 2025, texte](https://pmc.ncbi.nlm.nih.gov/articles/PMC11732425)) | Non |

**Simulation de ce travail, pas la littérature.** Sur signaux stationnaires à alpha proche de 1, l'écart-type d'alpha1 vaut 0,52 à 14 battements et 0,10 à 140. Un blocage vagal déplace alpha1 de 0,4 à 0,5 : le bruit d'un essai dépasse donc cet effet.

[Struzik 2004, préprint arXiv, texte](https://arxiv.org/pdf/q-bio/0410001) soutient la moitié de l'affirmation de départ. Le 1/f cardiaque se dégrade quand une branche autonome est relativement supprimée : H ≈ 0,09 chez 115 sujets sains, H > 0,2 chez 12 insuffisants cardiaques. Le plan est observationnel, sur 20 à 4 000 battements. L'article ne mentionne ni arousal ni émotion.

Le sens d'alpha1 n'identifie pas le mécanisme. L'atropine l'élève de 0,91 à 1,37 ; à l'exercice, il monte de 1,07 à 1,50 puis tombe à 0,38 ([Hautala 2003, résumé](https://europepmc.org/article/MED/12914561)). Passer de 15 à 6 respirations/min l'élève de 0,83 à 1,18 ([Penttilä 2003, résumé](https://europepmc.org/article/MED/14690492)). Il corrèle à 0,97 avec un ratio spectral pondéré ([Francis 2002, résumé](https://europepmc.org/article/MED/12122157)).

Aucun changement de DFA ou de β attribuable à un stimulus unique de 10 s n'a été trouvé. Sur 70 participants et 2 min, alpha1 sépare visionnage et calcul ou rappel, pas les deux régimes d'images ([Gu 2022, texte](https://www.frontiersin.org/journals/physiology/articles/10.3389/fphys.2022.897284/pdf)).

## Interactions cerveau-cœur pendant l'émotion

**Le couplage pendant l'émotion est rapporté, mais son lien à l'arousal n'est pas répliqué, et ces trois études n'analysent aucun paramètre apériodique.**

| | [Candia-Rivera 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC9173754) | [Fourcade 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11579222/) | [Kawashima 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC10906897/) |
|---|---|---|---|
| Statut | Revue, partiel | Revue, passages | Revue, passages |
| N | 32 + 27 ; résumé : 62 | 29 sur 45 | 15 sur 17, hommes |
| Stimulus | 60 s ; 35-117 s | VR, 270 ou 280 s selon nos notes | Musique, 3 min |
| Méthode | Modèle directionnel, fenêtre de 15 s | HEP, HF-HRV, modèle directionnel | Corrélations partielles |
| Résultat | Cœur→cerveau lié à l'arousal dans DEAP, absent dans MAHNOB | HEP, HF-HRV et alpha plus bas ; flux alpha-HF prévu non confirmé | Alpha2 corrélé à nHF et à l'arousal |
| Limite | Observationnel | Effet gamma exploratoire | Alpha non séparé du 1/f |

Le « causal » de Candia-Rivera désigne une précédence dans un modèle dirigé, sans intervention. Le maximum se situe à 15-20 s, les différences majeures à 20-30 s. Ces délais dépassent une vidéo de 10 s et ne se transposent pas.

Kawashima et Fourcade divergent sur le sens de la composante HF, avec des paradigmes différents. Un précédent utilise 110 images de 10 s (N = 22), en bandes classiques ([Valenza 2016, résumé](https://doi.org/10.1098/rsta.2015.0176)). Inférence de cette recherche : 10 s voient surtout la modulation vagale, et l'effet sympathique se chercherait après le stimulus.

## Liens apériodiques cerveau-cœur et nouveauté de la question

**L'affirmation « uniquement au repos » est dépassée : le projet doit étendre ou tester Catrambone 2026.**

| Étude | Statut | N | Condition | Résultat |
|---|---|---|---|---|
| [Catrambone 2026, TBME](https://pubmed.ncbi.nlm.nih.gov/42636116/) | Revue, résumé seul | 27 | Repos, posture, vidéo émotionnelle | Cœur→EEG apériodique dominant ; affaibli en orthostatisme, renforcé sous émotion |
| [Catrambone 2025, EMBC](https://pubmed.ncbi.nlm.nih.gov/41336326/) | Actes, résumé seul | 20 | Repos | Couplage des exposants 1/f EEG et période cardiaque ; préliminaire |
| [Iimuro 2026, FENS](https://world-wide.org/fens-26/aperiodic-neural-activity-posterior-0448ecf4) | Poster, extrait | 128 | Repos, MEG-ECG | Exposant cingulaire postérieur corrélé à LF/HF |
| [Catrambone 2021](https://doi.org/10.1098/rsta.2020.0260) | Revue, résumé | 24 | Test au froid | Spectres multifractals modifiés ensemble |

Formulation de remplacement : le couplage apériodique cerveau-cœur a surtout été étudié au repos, et une étude de 2026 l'étend à la vidéo émotionnelle.

Le résumé laisse des inconnues : origine des données, durée des stimuli, usage de notes d'arousal, traitement de l'artefact cardiaque. Le texte intégral n'a pas pu être ouvert. Sans lui, nous ne pouvons pas reproduire le modèle DiCa-BHI : notre test sera conceptuel.

**Ce qui semble encore ouvert :** le lien exposant EEG-exposant RR sous émotion ; le suivi intra-personne de l'arousal noté ; la dissociation arousal-valence ; la survie au contrôle cardiaque ; une réplication hors du groupe Pise-Milan.

**Limite.** Les recherches ne sont pas systématiques : web et Europe PMC, sans Scopus ni Web of Science. IEEE Xplore a renvoyé des pages vides. Une requête en texte intégral donnait 50 résultats, dont 12 titres parcourus.

## Pièges méthodologiques

**Quatre artefacts peuvent produire un faux couplage : l'ECG, le muscle, le stimulus partagé et la dérive.** La colonne « effet attendu » donne des inférences de cette recherche.

| Piège | Preuve | Effet attendu | Parade |
|---|---|---|---|
| Champ cardiaque | ECG résiduel après ICA, plus décodable en EEG qu'en MEG. En MEG, raidissement avec l'âge dans 25 % des options avec composantes ECG, 0,5 % sans ([Schmidt 2025, texte](https://elifesciences.org/articles/100605)) | Corrélation EEG-cœur par construction | Pente ECG en covariable ; cohérence résiduelle rapportée |
| Muscle | Détecté au vertex au-dessus de 8-12 Hz à 15 % de contraction ([Goncharova 2003, texte](https://www.neurotechcenter.org/sites/default/files/misc/EMG%20contamination%20of%20EEG%20spectral%20and%20topographical%20characteristics.pdf)) ; aucune source ne prouve 30-45 Hz sûre | Faux aplatissement | Proxy EMG par essai ; plusieurs bandes |
| Yeux | Le delta caché déplace l'exposant de 0,50 à 0,72 (Gerster) | Ajustement biaisé | Démarrer vers 2-3 Hz |
| Stimulus partagé | ISC : EEG 0,07 ; fréquence cardiaque 0,04 ; N = 92 ([Madsen & Parra 2022, texte](https://pmc.ncbi.nlm.nih.gov/articles/PMC9802497)) | Couplage dû au contenu | EEG de A contre cœur de B, même vidéo |
| Surrogats | Décalage circulaire et randomisation de phase : jusqu'à 100 % de faux positifs ([Harris, préprint, texte](https://storage.prod.researchhub.com/uploads/papers/2025/11/22/2020_44uWnQ5.11.29.402719v3.full.pdf)). **Conflit :** Fourier recommandé en cardiovasculaire ([résumé](https://www.bohrium.com/paper-details/surrogate-data-analysis-for-assessing-the-significance-of-the-coherence-function/812347208341913600-3906)) | Faux positifs | Permutation entre sessions |
| Fatigue et âge | Sens de la fatigue incohérent ; exposant plus bas avec l'âge ([Merkin 2023, résumé](https://www.biorxiv.org/content/10.1101/2021.08.31.458328v1.full.pdf)) | Corrélation gonflée | Ordre dans le modèle ; centrage par personne |
| Concaténation | Biais faible sur signaux stationnaires ([Chen 2002, texte](https://arxiv.org/abs/physics/0111103)) ; aucune validation sur essais cardiaques | Réponse évoquée lue comme alpha1 | Soustraire la réponse évoquée |

**Simulation de ce travail.** Une baisse évoquée de 2 écarts-types fait passer alpha1 concaténé de 1,067 à 1,338. Une condition plus réactive paraîtrait donc avoir un alpha1 plus élevé. Seuls le sens et l'ordre de grandeur comptent.

## Implications pour notre dataset et notre protocole

**Recommandation : tester le lien par essai avec la fréquence cardiaque, réserver alpha1 aux regroupements, rendre le contrôle cardiaque obligatoire.**

### Faits

| Élément | Valeur |
|---|---|
| Effectif | 383 participants, 690 enregistrements (article du dataset, `docs/Dataset_Paper.pdf`, brouillon sans revue) |
| Vidéos | 252 de 10 s ; objectif de 108 par personne, dont 9 neutres fixes ; fichiers non publiés |
| Essai | 5 s de préparation, 10 s de vidéo, curseurs |
| Repos | Yeux ouverts et fermés, 1 min chacun (Fig 1B) |
| ECG | 1 000 Hz, seulement coupe-bande 50 Hz ; pas de pics R publiés |
| PREPROCESSED | 0,5-48 Hz, référence moyenne, ICLabel. **Cœur non rejeté** |
| CURATED | Enregistrements non traités |
| P001, jour 1 | 36 vidéos dans un segment de 857 s (métadonnées) ; environ 86 bpm, mesurés au repos et sur la tâche d'artefacts |

**Conflit à résoudre dans `labels_train.csv`.** La Fig 1C indique 54 vidéos par session, P001 en a 36, et nos notes calculent environ 79 notes par enregistrement.

**Calculs de ce travail, pour P001.** Une vidéo fait 14 battements. Le segment en contient environ 1 230, les vidéos environ 515, soit 42 % du segment.

### Recommandations

| Niveau | EEG | Cœur | À exclure |
|---|---|---|---|
| **Essai de 10 s** | Exposant et offset, régression censurée 2-33 Hz ; fidélité estimée à environ 0,7 (ce travail) | Variation de fréquence cardiaque ; RR de 0 à 20 s et plus ; RMSSD avec réserves ; pente ECG | Alpha1, alpha2, β, entropie |
| **Condition regroupée** | Spectres moyennés, FOOOF autorisé | Alpha1 si au moins 12 essais, environ 168 battements | Les 9 neutres seuls, sous 160 battements |
| **Session** | Exposant moyen ; repos de 1 min en contexte seulement | Alpha1 et alpha2 sur RR continus ; β comme mesure bruitée | Lecture causale d'une corrélation entre personnes |

**Essai.** Modèle cible, proposé par cette recherche :

`exposant ~ arousal_intra + arousal_inter + valence_intra + FC_intra + FC_inter + pente_ECG + proxy_EMG + ordre + (1 + arousal_intra | sujet) + (1 | vidéo)`

Les 5 s de préparation servent de référence, comme chez Borah. Ajouter une analyse sur la fin de vidéo, car une note unique reflète surtout le pic et la fin ([Fredrickson & Kahneman, via Kahneman 1993, résumé](https://ius.uzh.ch/dam/jcr:5ae9adc9-61ec-4174-b37c-4b752f36c23b/Kahnemann%20et%20al.%20-%20When%20More%20Pain%20is%20Preferred%20to%20Less%20(1993).pdf)). Sans fichiers vidéo, luminance et son ne sont pas calculables : l'effet aléatoire vidéo les remplace en partie.

**Condition.** Sur 36 vidéos, on obtient au plus trois groupes de 12 : utiliser des terciles d'arousal. Comparer à des pseudo-essais découpés dans les RR continus. Rapporter alpha1 avec LF, HF et une respiration dérivée de l'ECG.

**Session.** Les 857 s dépassent le plancher de 120 s, mais 1 230 battements restent sous les 1 500 de Chou. Simulation de ce travail : à 14 min, β garde un écart-type de 0,45. Le segment mélange vidéo, préparation et notation.

**Prétraitement.** Le filtre interdit l'exemple 40-60 Hz de Gerster. Avec IRASA à h_max = 2, la borne haute doit rester à 24 Hz ou moins (calcul de ce travail). Sensibilité : 4-40 Hz pour comparer à Borah, 30-45 Hz signalée à risque.

Reprendre CURATED avec rejet des composantes cardiaques, puis comparer les pipelines. CURATED sert aussi au proxy EMG à 70 Hz et plus. Comparer avec et sans `flagged_outliers`, car ce filtre utilise les notes elles-mêmes. Grouper toute validation ML par personne, car une personne peut porter plusieurs identifiants.

## Lacunes et hypothèses testables

**Cinq hypothèses couvrent la question, et chaque résultat négatif reste informatif.** Tests bilatéraux, car la littérature se contredit.

| # | Hypothèse | Mesure | Si négatif |
|---|---|---|---|
| H1 | L'exposant de 10 s varie avec l'arousal intra-personne, plus qu'avec la valence | Coefficients du modèle cible | L'effet DEAP ne se transpose pas à 10 s ; « arousal seul » tombe si les coefficients sont égaux |
| H2 | H1 survit au contrôle cardiaque | PREPROCESSED contre CURATED sans cœur ; pente ECG | L'effet est probablement cardiaque |
| H3 | Exposant et fréquence cardiaque covarient au-delà du stimulus partagé | Paires réelles contre paires croisées, même vidéo | Entraînement commun, pas couplage |
| H4 | Alpha1 et exposant changent ensemble entre terciles d'arousal | 12 essais ou plus, réponse évoquée soustraite, nul par pseudo-essais | Rien de détectable à cette durée ; Catrambone 2026 n'est pas réfuté, sa mesure diffère |
| H5 | L'apériodique ajoute à la puissance de bande pour prédire l'arousal | Bande brute, pics ajustés, apériodique, combinaisons ; validation par personne | La bande brute contient déjà cette variance |

**Lacunes.** Il manque le texte de Catrambone 2026 et une fidélité par essai en tâche émotionnelle. Il manque aussi une validation de FOOOF sur spectres RR et de la concaténation d'essais RR.

## Références

### Les dix références d'Iliane

Toutes existent. La 6 est un préprint. La 10 est un résumé de congrès.

| # | Publication réelle | Lien | Relecture par les pairs | À corriger |
|---|---|---|---|---|
| 1 | Candia-Rivera, Catrambone, Thayer, Gentili, Valenza. PNAS 119(21):e2119599119, 2022 | [PMC9173754](https://pmc.ncbi.nlm.nih.gov/articles/PMC9173754) | Oui | Titre avec « brain–body ». Résumé : 62 sujets ; Méthodes : 32 + 27 = 59. Pas d'analyse apériodique |
| 2 | Fourcade et al. Psychophysiology 61(12):e14696, 2024 | [PMC11579222](https://pmc.ncbi.nlm.nih.gov/articles/PMC11579222/) | Oui, plus préprint bioRxiv | Ajouter la revue. Pas d'analyse FOOOF ou 1/f |
| 3 | Kawashima, Shiratori, Amano. PLoS ONE 19(3):e0298961, 2024 | [PMC10906897](https://pmc.ncbi.nlm.nih.gov/articles/PMC10906897/) | Oui | Rien sur la citation. Alpha non corrigé du 1/f |
| 4 | Borah, Pathak, Banerjee. bioRxiv 2024 ; Imaging Neuroscience 3:imag_a_00451, 2025 | [Préprint](https://www.biorxiv.org/content/10.1101/2024.03.11.584477v1.full) ; [publié](https://doi.org/10.1162/imag_a_00451) | Préprint non ; publié oui | Citer le titre publié, entièrement différent : « Inhibition of thalamic relay nuclei… ». Effet global marginal |
| 5 | Deodato, Melcher, Vuilleumier. Psychophysiology 62(7):e70103, 2025 | [PubMed](https://pubmed.ncbi.nlm.nih.gov/40665720/) | Oui | Ajouter les auteurs. Peur contre neutre : arousal non isolé. Mesure après le clip |
| 6 | Park, Hacker, Cho, Xie, Simmons, Tan, Leuthardt, Brunner, Willie. medRxiv, 2026 | [medRxiv](https://www.medrxiv.org/content/10.64898/2026.06.02.26354146v1.full) | Non | Ajouter les auteurs. Signaler le préprint. Arousal non noté. Convention de signe à part |
| 7 | Gerster et al. Neuroinformatics 20(4):991-1012, 2022 | [PMC9588478](https://pmc.ncbi.nlm.nih.gov/articles/PMC9588478) | Oui | Ajouter la revue. Rien sur l'émotion ni les fenêtres courtes. Ne pas confondre avec « Gerster 2026 » |
| 8 | Struzik, Hayano, Sakata, Kwak, Yamamoto. Physical Review E 70(5):050901, 2004 | [arXiv](https://arxiv.org/abs/q-bio/0410001) | Oui, plus arXiv | Ajouter la revue. Ne parle pas d'arousal. Version PRE non ouverte |
| 9 | Catrambone, Cairo, Bari, Singh, Porta, Valenza. IEEE EMBC 2025, p. 1-4 | [PubMed](https://pubmed.ncbi.nlm.nih.gov/41336326/) | Actes ; relecture non vérifiée | Ajouter les auteurs. Étude préliminaire. Résumé seul |
| 10 | Iimuro, Otsuru, Ikarashi, Inoue, Hiraga, Nagasaka, Shirozu, Onishi. Poster FENS Forum 2026 | [World Wide](https://world-wide.org/fens-26/aperiodic-neural-activity-posterior-0448ecf4) | Non, résumé de congrès | Vrai titre : « Aperiodic neural activity in the posterior cingulate cortex reflects cardiac sympathovagal balance… ». Résultats connus par extrait ; page retirée. Mesure LF/HF |

### Autres sources utilisées

Toutes sont liées dans le texte, avec leur statut.

- **Lien direct et artefact :** Catrambone 2026, Catrambone 2021, Schmidt 2025.
- **EEG :** Kałamała 2024 et 2026, McKeown 2024, Lendner 2020, Wilson 2022, Fan 2026, Lee 2026, Gao 2017, Salvatore 2024, Chakravarty 2025.
- **Cœur :** Shaffer 2017, Baek 2015, Munoz 2015, Chou 2021, Peña 2009, Bigger 1996, Hautala 2003, Penttilä 2003, Francis 2002, Gu 2022, Candia-Rivera 2025, Chen 2002.
- **Couplage et pièges :** Valenza 2016, Goncharova 2003, Madsen & Parra 2022, Harris (préprint), Merkin 2023.

## Suites données dans le projet (ajout du 11 novembre 2026)

- La recommandation de la section 9 a été suivie : par vidéo, exposant EEG et variation de fréquence cardiaque ; 1/f cardiaque réservé aux regroupements (H4).
- Pour le contrôle cardiaque, l'ICA a été essayée puis écartée : elle ne retirait pas la fuite. Le projet utilise la soustraction d'un modèle de battement (voir `docs/TRAVAIL_EN_COURS.md`).
- Le réglage de l'exposant a été choisi à l'aveugle des notes sur l'ensemble d'exploration : régression censurée 3–30 Hz.

---

# Partie 2 — Pistes après H1-H3

## Respiration, multimodal et décodage d'abord

### 1. Synthèse

**Trois pistes dominent : contrôler la respiration, tester si l'EEG apporte quelque chose au-delà de la pupille et de la conductance, et décoder l'arousal sans fuite.** Elles réutilisent les colonnes par essai déjà calculées et les signaux enregistrés mais pas encore extraits. Elles restent lisibles que H1 à H3 sortent positives ou nulles. Les pistes cardiaques avancées (DFA regroupé, potentiel évoqué cardiaque, couplage dirigé) sont plus coûteuses et plus fragiles sur des vidéos de 10 s.

Il reste environ 19 jours calendaires jusqu'au 30 novembre 2026, rédaction comprise. Nous proposons de réserver les 4 derniers jours à l'écriture, et 2 à 3 jours au socle de robustesse de la section 3, qui n'est pas optionnel. Avec deux ou trois personnes en parallèle, les pistes 1 à 4 tiennent. Les pistes 5 à 7 ne valent que si l'équipe est en avance.

**Contrainte commune.** La fidélité intra-essai de l'exposant (moitié contre moitié) vaut environ 0,24 après correction EMG. Par Spearman-Brown, l'essai entier atteint environ 0,39 (calcul de ce travail). Toute corrélation par essai sera donc fortement atténuée. Toute estimation sur une sous-fenêtre d'essai sera encore plus bruitée. Une vidéo de 10 s contient environ 13 battements.

| Rang | Piste | Valeur pour le jury* | Coût (jours) | Dépend de |
|---|---|---|---|---|
| 1 | Respiration comme confondant de H1-H3 | 3,95 | 3 | Extraction respiration |
| 2 | Modèle multimodal intra-personne | 4,40 | 5 | Extraction pupille et EDA |
| 3 | Décodage sans fuite : bande, apériodique, périphérique | 4,10 | 3 | Piste 2 pour le bras périphérique |
| 4 | Dynamique dans l'essai : début, plateau, fin | 3,65 | 2 | Colonnes par fenêtre existantes |
| 5 | Modèle décalé entre essais cerveau-cœur | 3,40 | 2 | Colonnes existantes |
| 6 | DFA alpha1 regroupé, validé par simulation | 2,75 | 4 | Temps des battements |
| 7 | Potentiel évoqué cardiaque (HEP) par arousal | 2,65 | 4 | EEG non nettoyé du cœur |

\*Notation de ce travail, sur 5 : méthode et preuve 35 %, apport 25 %, reproductibilité 25 %, question 15 %. Le rang pondère cette valeur par le coût. La piste 1 passe devant la 2 car elle protège directement le résultat confirmatoire pour un coût moindre.

### 2. Les pistes

#### Piste 1. La respiration peut produire ou masquer l'effet d'arousal

**Ce qu'elle montrerait.** Si l'effet de l'arousal sur l'exposant, et le couplage exposant-cœur, survivent à un contrôle de la respiration. L'exposant EEG est verrouillé en phase sur le cycle respiratoire, dans 53 des 62 canaux EEG au repos, et la modulation grandit avec la respiration profonde ([Kluger et al. 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10404236/)). La fréquence et le volume respiratoires modifient aussi l'arythmie sinusale, donc la fréquence cardiaque, sans changement vagal ([Grossman et al. 2006](https://pubmed.ncbi.nlm.nih.gov/16868273/)). Une émotion qui change la respiration crée donc un chemin commun vers le cerveau et le cœur.

**Méthode.** Par essai, extraire la fréquence respiratoire, l'amplitude de la ceinture (proxy du volume) et la part de la fenêtre passée en inspiration. Les ajouter en covariables, centrées par personne, au modèle confirmatoire. Proposition de ce travail : une médiation statistique arousal → respiration → exposant. La note étant donnée après la vidéo, l'ordre causal est faible. La version complète de Kluger (exposant résolu en temps, régression de la phase) est hors budget.

**Données et code.** Signal de ceinture, détection des cycles, un script d'extraction par session.

**Coût.** 3 jours, dont 1 à 2 pour l'extraction.

**Risques.** Avec 2 à 3 respirations par essai, la part d'inspiration varie surtout au hasard. Elle ajoute du bruit plus qu'un biais, sauf si l'apparition de la vidéo provoque une inspiration réflexe.

**Lecture.** H1 positive et stable : l'effet n'est pas un sous-produit respiratoire. H1 positive mais atténuée : rapporter la part médiée, sans conclure à une cause. H1 nulle : ajouter des covariables pour « faire apparaître » un effet est une analyse exploratoire, à étiqueter comme telle.

#### Piste 2. L'EEG apporte-t-il quelque chose au-delà de la pupille et de la conductance ?

**Ce qu'elle montrerait.** Si l'exposant EEG porte une information d'arousal absente des marqueurs périphériques, ou s'il n'en est qu'une lecture. Aucune étude trouvée ne confronte essai par essai l'exposant à ces marqueurs. En images de 6 s, pupille et conductance suivent l'arousal quelle que soit la valence, alors que la décélération cardiaque suit surtout la valence (−1,76 bpm pour le déplaisant, −0,81 pour le neutre) ([Bradley et al. 2008](https://pmc.ncbi.nlm.nih.gov/articles/PMC3612940/)).

**Méthode.** Par essai : pupille de 2 s à la fin de la vidéo moins la ligne de base, car le réflexe lumineux occupe 0,6-1,6 s ; amplitude phasique EDA à 1-4 s (décomposition CDA ou cvxEDA) ; fréquence cardiaque précoce et tardive (déjà en colonnes) ; respiration (piste 1) ; exposant. Modèle mixte : `note_arousal ~ signaux centrés par personne + (signaux | participant) + (1 | vidéo)`. Comparer la variance propre de chaque signal, et tester le gain de l'exposant au-delà de pupille et EDA. Ce modèle est une proposition de ce travail, fondée sur les latences de Bradley.

**Données et code.** Extraction pupille (interpolation des clignements) et EDA, qui n'existent pas encore. C'est l'investissement le plus lourd, mais il nourrit aussi les pistes 3 et la section 3.

**Coût.** 5 jours.

**Risques.** Les fichiers vidéo ne sont pas publiés, donc la luminance ne peut pas être régressée. L'effet aléatoire vidéo n'en absorbe qu'une partie, car chaque vidéo est vue par beaucoup de participants. Dans une étude de pupille, 39 % des essais ont été rejetés pour plus de 50 % d'interpolation ([étude pupille et récit](https://pmc.ncbi.nlm.nih.gov/articles/PMC7993253/)). Certains participants ne répondent pas en EDA.

**Lecture.** Si H1 est positive, la piste dit si l'effet est propre au cortex ou redondant avec l'éveil autonome. Si H1 est nulle mais que pupille et EDA suivent la note, l'arousal noté est bien mesurable dans ces données : le nul de l'EEG devient informatif.

#### Piste 3. Décoder l'arousal sans fuite comble un vide de la littérature

**Ce qu'elle montrerait.** Si l'exposant ajoute à la puissance de bande pour prédire l'arousal. Aucune comparaison directe apériodique contre bande pour l'arousal n'a été trouvée. Le seul travail apériodique-arousal sur DEAP ne décode pas ([Borah et al. 2024](https://www.biorxiv.org/content/10.1101/2024.03.11.584477v1)). La littérature DEAP est minée par la fuite : 87 % de 101 articles ont au moins un défaut, avec une précision gonflée jusqu'à 46 points ([Khan et al. 2025](https://arxiv.org/abs/2508.02417)).

**Méthode.** Même classifieur linéaire à régularisation fixe sur quatre jeux : (a) puissance de bande, (b) exposant et offset, (c) les deux, (d) bande corrigée de l'apériodique. Ajouter un bras périphérique (piste 2) comme référence. Trois validations côte à côte : intra-personne par essais groupés, sujet laissé dehors, puis sujet et vidéo laissés dehors ensemble ([partition par stimulus](https://bcmi.sjtu.edu.cn/~blu/papers/2021/2021-18.pdf)). Prétraitement et standardisation dans les plis d'entraînement. Rapporter l'AUC contre un nul par permutation et la distribution par personne.

**Données et code.** Colonnes existantes ; scikit-learn avec `GroupKFold`.

**Coût.** 3 jours.

**Risques.** L'exposant et l'offset identifient les sujets sur DEAP ([arXiv 2503.13465](https://arxiv.org/pdf/2503.13465)). Une validation non groupée gonfle donc surtout les traits apériodiques. Grouper par personne, pas par identifiant, car une personne peut en porter plusieurs. La fidélité de 0,39 plafonne la précision.

**Lecture.** La chute entre validation intra-personne et validation sujet-vidéo mesure la part d'identité dans le « décodage ». Un apériodique au hasard alors que le bras périphérique décode, avec les mêmes plis, est une preuve d'absence et non un échec de détection.

#### Piste 4. Séparer début, plateau et fin de la vidéo

**Ce qu'elle montrerait.** Si l'effet d'arousal change de sens au cours des 10 s. En images, l'exposant devient d'abord plus raide puis plus plat, dans un schéma biphasique ([Kałamała et al. 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC12235562/)). Un stimulus fait tourner le spectre même après retrait du potentiel évoqué ([Gyurkovics et al. 2022](https://www.jneurosci.org/content/42/37/7144)). Aucune étude trouvée ne suit l'exposant dans une vidéo émotionnelle.

**Méthode.** Les colonnes par fenêtre existent déjà. Exclure la première seconde, contaminée par la réponse évoquée. Tester l'interaction arousal × fenêtre. Pour un décours fin, appliquer la version événementielle de SPRiNT (fenêtres de 500 ms) sur des spectres moyennés par tercile d'arousal, comme [Rawls et Sponheim 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12134716/), dont le code est ouvert.

**Coût.** 2 jours, 4 avec SPRiNT par condition.

**Risques.** Les sous-fenêtres par essai sont très bruitées ; seule l'analyse par condition est crédible pour le décours fin. Multiplier les fenêtres multiplie les tests.

**Lecture.** Un effet confiné à la fin s'accorde avec une note qui reflète surtout la fin du clip. Un H1 nul sur l'essai entier peut masquer deux phases opposées : hypothèse exploratoire, pas un sauvetage.

#### Piste 5. Un modèle décalé entre essais pour la direction cerveau-cœur

**Ce qu'elle montrerait.** Si l'exposant d'un essai prédit la fréquence cardiaque du suivant mieux que l'inverse. Le modèle DiCa-BHI rapporte une causalité cœur → EEG apériodique renforcée sous émotion ([Catrambone et al. 2026](https://pubmed.ncbi.nlm.nih.gov/42636116/), [DOI](https://doi.org/10.1109/tbme.2026.3727058)), mais aucun code n'a été trouvé.

**Méthode.** Proposition de ce travail : modèle mixte croisé décalé sur la série des essais, avec la colonne d'écart aux essais voisins comme modérateur. Option : PySDG sur la session continue ([dépôt](https://github.com/dtu-digital-health/pysdg)), qui prend l'EEG et les temps de battements.

**Coût.** 2 jours ; plus 4 avec PySDG.

**Risques.** SDG a été appliqué sur des fenêtres de 15 s, et l'étude d'arousal qui l'utilise ne trouve pas le couplage alpha-HF prévu ([Fourcade et al. 2024](https://www.biorxiv.org/content/10.1101/2024.01.04.574165v1.full)). Une précédence statistique n'est pas une cause.

**Lecture.** Une asymétrie cohérente avec Catrambone constitue une réplication conceptuelle. Si H3 est nulle, ce modèle n'a pas de couplage à orienter : le garder en annexe.

#### Piste 6. DFA alpha1 regroupé par tercile, seulement après simulation

**Ce qu'elle montrerait.** Si la structure à court terme des intervalles RR change avec l'arousal. Aucun article ne valide alpha1 sur des segments concaténés de moins de 20 battements. La méthode transposable compte les motifs seulement à l'intérieur des segments ([Grandy et al. 2016](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4810375/)).

**Méthode.** Proposition de ce travail : boîtes de 4 à 12 battements qui ne traversent pas d'essai, variances moyennées par tercile d'arousal, réponse cardiaque évoquée soustraite. Valider d'abord sur des séries synthétiques à alpha connu, découpées en segments de 13 battements, et comparer à des surrogats. Au niveau session, alpha1 et alpha2 sur la série continue.

**Coût.** 4 jours.

**Risques.** Les jonctions créent de fausses corrélations ([PLoS One 2017](https://journals.plos.org/plosone/article?id=10.1371%2Fjournal.pone.0174144)). Alpha1 aux petites échelles dépend des grandes échelles ([PMC8775092](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8775092/)). La respiration modifie aussi la structure RR.

**Lecture.** Quel que soit H1-H3, un résultat ici ne vaut que si la simulation montre un biais faible. Sinon, rapporter la simulation seule comme résultat méthodologique.

#### Piste 7. Le potentiel évoqué cardiaque, en dernier

**Ce qu'elle montrerait.** Une lecture du lien cerveau-cœur à l'échelle du battement. Sous arousal élevé, un cluster fronto-central à 328-360 ms est plus négatif ([Fourcade et al. 2024](https://www.biorxiv.org/content/10.1101/2024.01.04.574165v1.full)).

**Méthode.** Époques verrouillées sur l'onde R, moyennées par tercile, avec des pics R surrogats comme contrôle.

**Coût.** 4 jours.

**Risques.** Piège propre au projet, inférence de ce travail : la soustraction d'un gabarit cardiaque retire la moyenne verrouillée sur le battement, donc une partie du HEP lui-même. Il faut repartir de l'EEG non nettoyé. Or aucun consensus n'existe pour retirer l'artefact de champ cardiaque, et les paramètres d'époque changent les valeurs ([Virjee et al.](https://www.biorxiv.org/content/10.1101/2024.07.23.604405.full)).

**Lecture.** Indépendante de H1-H3 ; utile seulement si les pistes 1 à 4 sont finies.

### 3. Robustesse et rapport

**Le socle de robustesse transforme un résultat, positif ou nul, en preuve.** Il coûte 2 à 3 jours et passe avant les pistes 4 à 7.

**Plus petit effet d'intérêt, fixé avant d'ouvrir les résultats.** Ancres proposées : |r| = 0,1 ou dz = 0,2 intra-personne ; pour le décodage, 2 à 3 points d'AUC. Ces ancres viennent de nos notes, pas d'une norme. Committer ce choix avec sa date. S'il est ajouté après le gel du plan confirmatoire, le dire.

**Verdict à trois issues.** Rapporter ensemble p, test d'équivalence TOST contre ± ce seuil ([Lakens et al. 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC6412612)) et facteur de Bayes ou HDI avec ROPE de ±0,1 unité standardisée ([Kruschke 2018](https://www.psychologicalscience.org/journals/ampps/2515245918771304/)). Issue : effet, équivalence à zéro, ou non concluant.

**Courbe de spécification.** Modèle : [Gil Avila et al. 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC11729367), 48 spécifications, facteurs de Bayes par spécification, inférence conjointe contre 500 courbes nulles ; méthode générale dans [Simonsohn et al. 2020](https://www.doi.org/10.1038/s41562-020-0912-z). Dimensions proposées : bande (3-30 Hz confirmatoire, 2-40, 4-40 comme Borah) ; méthode (régression censurée, specparam fixe ou avec coude) ; nettoyage cardiaque oui ou non ; correction EMG oui ou non ; région ; arousal continu ou en terciles ; avec ou sans essais signalés aberrants. Permuter les notes à l'intérieur de chaque sujet pour le nul. Marquer la spécification confirmatoire dans la courbe.

**Contrôles positifs.** Physiologique : pupille et EDA contre arousal (piste 2). Technique : exposant et alpha yeux ouverts contre yeux fermés sur le repos. Proposition de ce travail : injecter un changement d'exposant connu dans de vrais essais et mesurer le taux de récupération. Cela chiffre ce que la fidélité de 0,24 permet de détecter.

**Séparer confirmatoire et exploratoire.** Citer les commits du plan gelé et du sous-ensemble de nettoyage. Toute la section 2 est exploratoire, sauf mention contraire.

### 4. Ce qu'il ne faut pas faire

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

### 5. Références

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

---

# Partie 3 — Exposant EEG, arousal noté et signaux du corps

Recherche non systématique, arrêtée au 11 novembre 2026. Cette partie complète les deux
précédentes. Elle ne contient aucun résultat de nos données. Le niveau de lecture de chaque source
est indiqué : la plupart n'ont été lues qu'en résumé.

### 1. Ce qu'il faut retenir

1. **Une seule étude teste l'exposant EEG contre l'arousal noté essai par essai, et elle trouve le même
   sens que nous : plus d'arousal, spectre plus raide.** C'est Borah, Pathak et Banerjee (2025), sur DEAP.
   L'effet y est faible et à la limite de la significativité. Notre travail en est donc une réplication
   à grande échelle, pas une première.
2. **Ce sens contredit la lecture dominante « plus d'éveil, spectre plus plat »**, établie entre états
   très éloignés (veille, sommeil, anesthésie) et pour l'attention. L'arousal émotionnel et la vigilance
   ne sont probablement pas la même chose pour l'exposant. C'est le point de discussion central.
3. **Aucune étude trouvée ne confronte l'exposant à la pupille, à la conductance de la peau, au cœur et
   à la respiration dans un même modèle.** Borah et al. disposaient de ces signaux dans DEAP et ne les
   ont pas analysés. L'analyse multimodale est donc originale.
4. **Que les signaux du corps suivent mal la note individuelle est un résultat attendu.** La cohérence
   entre l'émotion rapportée et la physiologie est faible et variable d'une personne à l'autre. De plus,
   les effets classiques de la pupille et de la conductance sont des effets de contenu (image excitante
   contre image neutre), c'est-à-dire des effets entre stimuli, que notre effet fixe vidéo retire.
5. **La pupille sans correction de luminance est presque inutilisable sur de la vidéo** : la corrélation
   avec l'arousal noté passe de 0,26 à 0,65 après correction. Nous n'avons pas les vidéos : la pupille ne
   peut servir de contrôle positif qu'à l'intérieur d'une même vidéo.

### 2. Exposant apériodique et arousal émotionnel

| Étude | Lecture | N | Stimuli | Résultat |
|---|---|---|---|---|
| [Borah, Pathak, Banerjee 2025, Imaging Neuroscience](https://pmc.ncbi.nlm.nih.gov/articles/PMC12319808/) | Texte, en grande partie | 32 recrutés, 4 exclus | DEAP : 40 clips musicaux de 60 s, note d'arousal de 1 à 9 | FOOOF 4-40 Hz, modèle mixte avec pentes aléatoires. Exposant : β = +0,016 par point, p = 0,049 ; région centrale β = +0,035, p < 0,001. Alpha pariéto-occipital diminué. Aucun effet global de la valence |
| [Prépublication du même groupe, bioRxiv 2024](https://www.biorxiv.org/content/10.1101/2024.03.11.584477.full.pdf) | Titre et résumé | 32 | DEAP | « L'arousal, pas la valence, est représenté dans l'activité apériodique » ; comparaison arousal haut contre bas |
| [Étude sur la peur, Psychophysiology 2025](https://pubmed.ncbi.nlm.nih.gov/40665720/) | Résumé | 36 | Clips neutres ou effrayants, puis repos yeux fermés | Après la peur : exposant et offset **plus faibles** (spectre plus plat), sans changement oscillatoire |
| [Mocchi et al. 2024, Scientific Reports](https://dare.uva.nl/id/5c11e58e-fb53-40db-8fd2-21ca68d0abd6) | Résumé | Patients, EEG intracrânien | Sons rares (oddball), pupille | La pente suit l'état tonique et phasique ; les stimuli saillants la déplacent ; relation en U inversé avec la réponse gamma |
| [Lendner et al. 2020, eLife](https://elifesciences.org/articles/55092) | Résumé, déjà cité | 4 jeux de données | Veille, sommeil, propofol | Spectre plus raide quand l'éveil baisse (30-45 Hz) |
| [Waschke et al. 2021, eLife](https://elifesciences.org/articles/70068/peer-reviews) | Résumé et relecture | — | Anesthésie ; attention multimodale | L'attention **aplatit** le spectre, indépendamment de l'alpha |
| [Pfeffer et al. 2022, eLife](https://elifesciences.org/articles/71890) | Extrait de recherche seulement | MEG | Repos, pupille | L'arousal lié à la pupille s'accompagne de changements étendus de la composante apériodique |

**Lecture.** Deux familles de résultats s'opposent en apparence :

- vigilance, attention, état après la peur : plus d'activation, spectre plus plat ;
- arousal émotionnel noté pendant une vidéo (Borah, et nous) : plus d'arousal, spectre plus raide.

Borah et al. proposent un mécanisme : l'arousal émotionnel renforcerait l'inhibition des noyaux relais
du thalamus, ce qui raidit le spectre et réduit l'alpha. Ce mécanisme vient d'une simulation, il n'est
pas testé directement. Trois explications plus prudentes restent ouvertes :

- **La plage de fréquences.** Les travaux sur la vigilance utilisent souvent 30-45 Hz, Borah 4-40 Hz,
  nous 3-30 Hz sans l'alpha. L'exposant n'a pas le même sens partout dans le spectre.
- **La réponse évoquée.** Un stimulus fait « tourner » le spectre aux basses fréquences
  ([Gyurkovics et al.](https://eprints.gla.ac.uk/282473/1/282473.pdf), extrait). Une vidéo plus
  saisissante pourrait raidir le spectre par ce biais.
- **Le muscle.** L'activité musculaire du visage ajoute de la puissance au-dessus de 30 Hz et aplatit
  le spectre. Nous l'avons en covariable, et notre plage s'arrête à 30 Hz.

### 3. Les signaux du corps et l'arousal noté

| Signal | Ce que dit la littérature | Source et lecture |
|---|---|---|
| Pupille | Plus grande pour les images excitantes, plaisantes ou non, après le réflexe lumineux ; covarie avec la conductance | [Bradley et al. 2008](https://pmc.ncbi.nlm.nih.gov/articles/PMC3612940/), résumé |
| Pupille sur vidéo | Sans correction de luminance : r = 0,26 avec l'arousal noté. Avec un modèle de luminance calibré par personne : r = 0,65 (linéaire), 0,77 (XGBoost). 47 participants, 32 clips | [Pansara et al. 2025, arXiv](https://arxiv.org/abs/2504.13886), résumé, non relu par des pairs |
| Conductance de la peau | Suit l'arousal quelle que soit la valence ; la cohérence avec l'émotion rapportée augmente pendant le film mais reste faible | [Étude 2023](https://pubmed.ncbi.nlm.nih.gov/37282750/), extrait |
| Fréquence cardiaque | Résultats « plutôt non concluants » ; dépend du mode d'induction (image ou film) ; la décélération suit surtout la valence | [Revue](https://pmc.ncbi.nlm.nih.gov/articles/PMC9710534), extrait ; Bradley 2008 |
| Cohérence en général | Soutien empirique irrégulier ; très variable selon les personnes (jusqu'à 0,9 chez certains) ; plus forte pour les films intenses | [Brown et al. 2019](https://read.qxmd.com/read/30869944/coherence-between-subjective-experience-and-physiology-in-emotion-individual-differences-and-implications-for-well-being), extrait |
| EEG contre périphérie | Sur DEAP, l'EEG prédit l'arousal un peu mieux que les signaux périphériques (+7 points), qui font mieux sur la valence | [Comparaison indépendante du sujet](https://www.emeraldinsight.com/insight/content/doi/10.1108/ACI-03-2022-0080/full/html), extrait |

**Lecture.** Trois points orientent la suite.

- **Les effets classiques sont des effets entre stimuli.** Bradley compare des catégories d'images.
  Pansara prédit la note de chaque participant pour chaque clip, mais l'essentiel de cette prédiction
  peut venir du clip. Avec un effet fixe vidéo, il ne reste que l'écart de la personne à la vidéo.
- **Cet écart individuel est la partie la moins fiable de la note.** Le consensus entre personnes est
  plus faible pour l'arousal que pour la valence
  ([étude de 1997 citée par la recherche](https://www.academia.edu/157885/PDF_File), extrait, ancienne).
- **La décomposition de la variance des notes en part « vidéo » et part « individuelle » n'a pas été
  trouvée** dans la littérature consultée. Nous pouvons la faire.

### 4. Ce qui manque dans la littérature, et que nos données permettent

| Lacune | Ce que nous avons |
|---|---|
| Exposant contre signaux du corps dans un même modèle | Les six signaux par essai, environ 240 participants |
| Séparer l'arousal « de la vidéo » de l'arousal « de la personne » | Chaque vidéo est vue par beaucoup de participants |
| Réplication de Borah hors DEAP, avec plus de 28 personnes | Environ 15 000 essais, réglages figés à l'aveugle |
| Effet par région (central le plus fort chez Borah) | Exposants frontal, central et postérieur déjà extraits |
| Contrôle de l'artefact cardiaque et de la respiration | Faits (H2, analyse respiration) |

### 5. Approfondissements proposés

Tous sont exploratoires et utilisent les tables déjà extraites.

**A. Arousal de la vidéo contre arousal de la personne (priorité 1).** Pour chaque essai, la note se
décompose en deux parts : la moyenne de la vidéo chez les *autres* participants (ce que la vidéo fait à
tout le monde), et l'écart de la personne à cette moyenne. Chaque signal est modélisé avec ces deux
parts, sans effet fixe vidéo. Cela répond à trois questions :
- les signaux du corps suivent-ils l'arousal de la vidéo, comme le prévoit la littérature ? C'est le
  vrai contrôle positif, valable pour la conductance, le cœur et la respiration. Pour la pupille, la
  luminance de la vidéo le rend ininterprétable, et il faudra le dire ;
- l'exposant suit-il l'arousal de la vidéo, celui de la personne, ou les deux ?
- l'effet par point est-il comparable à celui de Borah (+0,016), qui n'avait pas d'effet fixe vidéo ?

**B. Part de la note due à la vidéo (priorité 1, très rapide).** Quelle fraction de la variance des
notes d'arousal et de valence vient de la vidéo, de la personne, et du reste ? Elle fixe le plafond de
ce qu'un signal peut expliquer dans notre modèle à effet fixe vidéo.

**C. Régions (priorité 2).** Refaire H1 et le modèle multimodal avec les exposants frontal, central et
postérieur. Prédiction tirée de Borah : effet le plus fort en central.

**D. Fiabilité et atténuation (priorité 2).** La stabilité de l'exposant par demi-vidéo est de 0,24.
Estimer la fiabilité de chaque signal du corps de la même façon n'est pas possible sans réextraction,
mais on peut au moins donner l'effet de l'exposant corrigé de son manque de fiabilité, en le présentant
comme une borne.

**E. Extrémité de la valence (priorité 3).** L'arousal augmente quand la valence s'éloigne du neutre.
Tester l'exposant contre |valence − 5| vérifierait que l'effet de l'arousal n'est pas porté par les
seules vidéos négatives.

**Non retenu.** Corriger la pupille de la luminance (vidéos non publiées) ; sous-groupe des
« répondeurs » en conductance (choix arbitraire, risque de sur-ajustement) ; décodage par apprentissage
automatique (c'est la piste 3).

### 6. Limites de cette recherche

- Sources lues surtout en résumé ou en extrait ; seul Borah 2025 a été lu en grande partie.
- Pfeffer 2022, Mocchi 2024 et Lendner 2020 n'ont pas pu être ouverts en texte intégral.
- Aucune méta-analyse de la cohérence intra-personne entre note d'arousal et conductance ou fréquence
  cardiaque n'a été trouvée.
- La prépublication Pansara 2025 n'est pas relue par des pairs.

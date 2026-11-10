# État de l'art : arousal et dynamique apériodique du cerveau et du cœur

*Cor Loquitur — 7 novembre 2026. Recherches non systématiques ; chaque source indique son niveau de lecture.*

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

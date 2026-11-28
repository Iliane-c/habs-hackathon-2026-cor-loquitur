# Cor Loquitur — état du travail (15 novembre 2026)

Ce document résume ce qui est déjà fait dans ce dépôt, pour que l'équipe puisse s'y retrouver et
travailler sans se marcher dessus. Il ne contient aucune donnée de participant ni aucun résultat de la
phase de confirmation.

## 1. La question

L'arousal émotionnel se traduit-il par une modification conjointe de la dynamique apériodique (1/f) du
cerveau et du cœur ?

Le projet se positionne comme un **test et une extension** de Catrambone et al. (2026, IEEE TBME), qui
rapportent un couplage apériodique cœur-cerveau renforcé pendant des vidéos émotionnelles. Nous
ajoutons le suivi de l'arousal noté essai par essai, la distinction arousal-valence, un contrôle de
l'artefact cardiaque et environ 300 participants.

## 2. Ce que les données permettent, et ce qu'elles ne permettent pas

- Chaque vidéo dure **10 s**, soit environ 13 battements. C'est trop court pour une mesure 1/f du cœur
  par vidéo : le 1/f cardiaque ne peut se mesurer que sur des regroupements d'essais ou par session.
- Par vidéo, on mesure donc l'**exposant apériodique de l'EEG** et la **variation de fréquence
  cardiaque**.
- Environ 89 % de la variance de l'arousal se joue à l'intérieur des personnes : les analyses se font
  à l'intérieur de chaque personne.
- Les données PREPROCESSED contiennent une **fuite du signal cardiaque dans l'EEG** (visible chez la
  moitié des participants du pilote). C'est la menace principale pour un lien cerveau-cœur.

## 3. Les hypothèses

| | Hypothèse | Règle de décision (figée le 11/11) |
|---|---|---|
| H1 | L'exposant EEG d'une vidéo varie avec l'arousal noté, à l'intérieur de chaque personne | IC 95 % de l'effet intra-personne excluant 0 |
| H1b | …davantage qu'avec la valence | L'effet de l'arousal est plus grand que celui de la valence, signes mis à part : la différence des deux tailles d'effet a un IC 95 % au-dessus de 0 |
| H2 | L'effet de H1 survit au contrôle de l'artefact cardiaque | Même sens et IC excluant 0 dans les deux contrôles (nettoyage de 30 participants ; covariables fuite et fréquence cardiaque) |
| H3 | Exposant EEG et réponse cardiaque covarient au-delà de la vidéo regardée | IC excluant 0 **et** dépassement du témoin « même vidéo, autre personne » (p < 0,05) |

H4 (1/f cardiaque sur des regroupements d'essais) et H5 (prédiction de l'arousal) sont secondaires. Elles
n'ont pas été testées au lancement unique ; elles sont traitées après coup, comme analyses exploratoires
(`analysis/archive/analysis/exponents.py` et `analysis/decode.py`, section 5 bis).

## 4. Démarche : exploration, puis confirmation

Les participants sont séparés une fois pour toutes (`analysis/config/split_v1.json`, tiré au hasard par cohorte) :

- **Exploration (63 participants)** : sert à choisir les réglages. Les 8 participants regardés pendant
  le pilote y sont placés d'office.
- **Confirmation (253 participants)** : les hypothèses y sont testées **une seule fois**, avec le code
  et les réglages figés avant de regarder le moindre résultat.

**Ne jamais lancer d'analyse exploratoire sur l'ensemble de confirmation.** Toute analyse ajoutée après
le lancement doit être présentée comme exploratoire.

## 5. Ce qui est fait

| Étape | État | Où |
|---|---|---|
| État de l'art (exposant EEG, cœur, couplage cerveau-cœur et métriques, pièges, limites, prédiction) | Fait, condensé le 12/11 en neuf sections ; parties 10 à 14 ajoutées depuis (alignement contrastif, données pour pré-entraîner, amélioration du modèle multimodal, réentraînement d'un encodeur pré-entraîné, recette d'entraînement) | `docs/STATE_OF_THE_ART.md` |
| Pistes de suite après H1 à H3, avec l'état de chacune et ce qui reste à faire | Écrites le 11/11, mises à jour le 15/11 | `docs/journal/PISTES_SUITE.md` |
| Extraction des mesures par essai | Fait, testé | `extraction/` |
| Choix du réglage EEG, à l'aveugle des notes | Fait | `analysis/archive/analysis/explore.py`, `analysis/config/settings_v1.json` |
| Nettoyage cardiaque | Fait, vérifié sur 4 sessions | `extraction/clean.py`, `analysis/archive/analysis/clean_check.py` |
| Code de confirmation (H1 à H3) | Fait, testé sur simulations | `analysis/confirm.py` |
| Extraction de la confirmation | Faite : 418 sessions sur 425 (7 exclues à 998/999 Hz), dont 50 nettoyées | en local, `out/` |
| Mesures périphériques par essai (respiration, conductance de la peau, pupille) | Faites pour les 418 sessions, dans des fichiers à part | `extraction/peripheral.py` |
| Règles de décision et d'exclusion | Figées le 11/11, avant tout résultat | `analysis/confirm.py` |
| Lancement unique des tests | Fait le 11/11, code figé au commit `faa3815` | résultats en local, non commités |
| Analyses exploratoires après le lancement (voir la section 5 bis) | Faites, résultats en local | `analysis/` |
| Mesures d'oscillations et de mouvements des yeux par essai | Faites pour les 418 sessions, dans des fichiers à part | `extraction/extra.py` |
| Prédiction de l'arousal noté, sans fuite | Passage complet fait, résultats en local | `analysis/decode.py` |
| Modèle livrable de l'arousal noté (les 29 participants mis à part) | Modèle multimodal livré le 13/11 (cerveau, cœur, respiration, peau, sans la vidéo), moyenne de cinq modèles entraînés avec cinq graines, encodeurs alignés sur les enregistrements entiers et sur les participants d'exploration. Depuis le 14/11, par décision de l'équipe et sans qu'une règle le demande : la régression de chaque modèle apprend l'ordre des notes au lieu de deux classes, et la réponse est moyennée avec celle d'une régression sur 24 mesures par essai (corps, yeux, exposant, bandes) quand l'essai les a toutes. Repli sur le modèle à deux signaux (cœur et peau). La prédiction calcule donc aussi les mesures des yeux et des bandes, ce qui l'allonge ; appelé par `process.py`. Inchangé depuis le 14/11 : aucune variante testée depuis ne remplit sa règle | `model/`, `process.py` |
| Séries continues du cerveau et du corps, seconde par seconde | Extraites pour les 418 sessions, dans des fichiers à part | `extraction/series.py` |
| Alignement contrastif du cerveau et du cœur, avec ses contrôles (signal cardiaque, muscle, respiration, vidéos) | Fait, règle écrite avant le lancement, résultats en local | `analysis/align.py` |
| Modèle multimodal de l'arousal (un encodeur par modalité, alignement « une contre les autres », puis régression) comparé au modèle à deux signaux sur les mêmes essais | Fait, règle écrite avant le lancement, résultats en local | `analysis/fusion.py` |
| Améliorations du modèle multimodal, testées une à une sur les mêmes essais : encodeurs entraînés avec les notes, puissance par électrode, alignement sur plus d'enregistrements (les nôtres, puis un jeu externe, BBBD), vérification sur cinq graines, moyenne de cinq modèles, seuil propre à chaque personne, alignement plus long, alignement entre personnes sur la même vidéo, régression sur l'ordre des notes, moyenne avec le modèle des mesures par essai, objectif propre à chaque modalité, parties masquées avec une modalité abandonnée, corps lu 2 s après le cerveau, encodeur du cœur pré-entraîné (HuBERT-ECG) figé, puis avec ses deux dernières couches réentraînées, encodeurs pré-entraînés et figés pour tout le corps (HuBERT-ECG et Mantis), puis Mantis pour la respiration et la peau avec notre encodeur du cœur | Faites, règle écrite avant chaque lancement, résultats en local | `analysis/archive/analysis/finetune.py`, `analysis/archive/analysis/scalp.py`, `analysis/pretrain.py`, `analysis/archive/analysis/bbbd.py`, `analysis/pretrain_seeds.py`, `analysis/archive/analysis/ensemble.py`, `analysis/threshold.py`, `analysis/longer.py`, `analysis/archive/analysis/intersubject.py`, `analysis/ranking.py`, `analysis/blend.py`, `analysis/variants.py`, `analysis/heart_raw.py`, `analysis/heart_encoder.py`, `analysis/heart_tune.py`, `analysis/body_encoders.py` |
| Les trois encodeurs pré-entraînés du corps, avec leurs deux dernières couches réentraînées par l'alignement, puis avec des adaptateurs LoRA sur ces couches | Faits le 16/11, règle écrite avant chaque lancement, résultats en local ; dernières variantes de l'alignement | `analysis/body_tune.py`, `analysis/lora.py` |
| Fenêtres qui se recouvrent retirées des négatifs de l'alignement, choisi pour chaque groupe dans une boucle interne sur les seuls participants d'entraînement | Fait le 16/11, règle écrite avant le lancement, résultats en local | `analysis/negatives.py` |
| Recette d'optimisation (montée, cosinus, décroissance des poids), négatifs pris dans toutes les sessions du lot sauf même vidéo et perte sigmoïde (SigLIP), chacun choisi dans la même boucle interne | Faits le 17/11, règle écrite avant chaque lancement, résultats en local | `analysis/negatives.py --change schedule`, `cross` et `sigmoid` |
| Plus de personnes dans l'alignement : EEG et ECG de Pavlov et al. 2022 (OpenNeuro ds003838, CC0), choisi dans la même boucle interne | Fait le 19/11, règle écrite avant le lancement, résultats en local | `analysis/archive/analysis/openneuro_fetch.py`, `analysis/archive/analysis/pavlov.py`, `analysis/negatives.py --change external` |
| Moyenne de quatre modèles de nature différente, vérifiée sur deux séries de graines | Fait le 19/11, règle écrite avant le lancement, résultats en local | `analysis/stack.py` |
| Candidat combiné : corps pré-entraîné + négatifs entre sessions, moyenne de quatre, recentrage par séance | Fait le 19/11, règle écrite avant le lancement, résultats en local | `analysis/stack.py --session-shift` |
| Trois changements du modèle livré réunis (seuil par personne, ordre des notes, moyenne avec les mesures), testés sur les participants d'exploration, dont les notes n'ont servi à aucun choix sur ce modèle | Lancé une seule fois le 14/11 (le script refuse de tourner une seconde fois), règle écrite avant, résultats en local | `analysis/archive/analysis/holdout.py` |
| Couplage cerveau → cœur et cœur → cerveau, avec et sans le muscle | Fait, résultats en local | `analysis/archive/analysis/coupling.py`, `analysis/archive/analysis/heart_shape.py` |
| Potentiel évoqué cardiaque (HEP) par essai | Extrait pour les 418 sessions (fichiers à part), analysé, résultats en local | `extraction/hep.py`, `analysis/archive/analysis/hep.py` |
| Modèle SDG de Candia-Rivera (sympathique et vagal, dans les deux sens) | Séries continues extraites pour les 418 sessions (fichiers à part), analysé avec un témoin décalé, résultats en local | `extraction/sdg.py`, `analysis/archive/analysis/sdg.py` |
| Couplage des exposants 1/f de l'EEG et du cœur (session, jour à jour, blocs de 3 min) | Fait, sans téléchargement (battements déjà stockés), résultats en local | `analysis/archive/analysis/exponents.py` |
| Inventaire de tous les tests et corrections de Holm | À jour avec les analyses cerveau-cœur ; les variantes du modèle multimodal n'y sont pas | `analysis/multiplicity.py` |
| Socle de robustesse : plus petit effet d'intérêt, test d'équivalence, courbe de spécification, effet injecté | À faire (voir `docs/journal/PISTES_SUITE.md`, section 3) | |
| Réplication de H1 sur un jeu de données indépendant (FACED) | Lancée une seule fois le 12/11 sur les 123 participants (données hors du dépôt), résultats en local | `analysis/faced.py` |
| Figures de l'article | Trois figures tirées des fichiers de résultats (effets, prédiction, modèle multimodal), en local | `analysis/figures.py` |
| Article, présentation | À faire | |

### Résultats de l'exploration (aucune note regardée pour le choix)

- Réglage retenu : **régression log-log censurée sur 3–30 Hz (alpha 7–14 Hz exclu)**, moyenne de toutes
  les électrodes. Stabilité entre les deux moitiés d'une vidéo : 0,24 après correction du muscle. La
  mesure par vidéo est donc bruitée ; seul le grand nombre d'essais permet de détecter un effet.
- Les réglages FOOOF étaient moins stables ; le réglage 2–40 Hz paraissait plus stable, mais en partie à
  cause de l'activité musculaire.
- Nettoyage cardiaque : la fuite disparaît (rapport médian divisé par 50 à 300). L'exposant ne bouge
  presque pas, sauf sur la session la plus contaminée (−0,10) : la fuite peut bien fausser l'exposant.
- L'ICA prévue au départ ne retirait pas la fuite ; elle a été remplacée par la soustraction d'un modèle
  de battement (décision du 9/11).

## 5 bis. Analyses exploratoires faites après le lancement unique

Toutes portent sur l'ensemble de confirmation, après le lancement unique : elles sont **exploratoires**
et doivent être présentées ainsi. Chaque script énonce ses règles dans son en-tête, écrites avant de
regarder le résultat, et écrit un fichier JSON dans `out/confirmation/` (jamais commité).

| Question | Script | Sortie |
|---|---|---|
| La respiration explique-t-elle H1 ou H3 ? | `analysis/respiration.py` | `respiration.json` |
| L'exposant apporte-t-il quelque chose au-delà des signaux du corps (pupille, conductance, cœur, respiration) ? | `analysis/multimodal.py` | `multimodal.json` |
| Les signaux suivent-ils ce que la vidéo fait à tout le monde, ou l'écart de chaque personne ? Part de la note due à la vidéo ; effet par région | `analysis/levels.py` | `levels.json` |
| Le lien existe-t-il déjà avant la vidéo ? Vient-il des clignements ? Existe-t-il entre vidéos pour le cœur ? Suit-il la note des essais voisins (test placebo) ? | `analysis/archive/analysis/checks.py` | `checks.json` |
| H3 vient-il de l'artefact cardiaque (effet dose avec la fuite, sessions nettoyées) ? H1 est-il linéaire, lié à la valence extrême, présent pour les vidéos plaisantes et déplaisantes ? Les effets reposent-ils sur une personne, une cohorte, un jour ? | `analysis/archive/analysis/counter.py` | `counter.json` |
| Les oscillations ou les mouvements des yeux expliquent-ils H1, H3 ou l'apport de l'exposant ? H1 dépend-il de la méthode d'ajustement ? | `analysis/extras.py` | `extras.json` |
| Peut-on prédire l'arousal noté d'une personne et d'une vidéo jamais vues ? Avec quels signaux, et de combien un protocole négligent gonfle-t-il le score ? | `analysis/decode.py` | `decode.json` |
| Chaque organe prédit-il l'autre chez des personnes jamais vues, au-delà de la vidéo et du muscle ? Ce couplage change-t-il avec l'arousal noté ? Vient-il de l'artefact cardiaque ? | `analysis/archive/analysis/coupling.py` | `coupling.json` |
| Le potentiel évoqué cardiaque fronto-central suit-il l'arousal noté ? Au-delà de battements tirés au hasard, de l'onde T de l'ECG et de la fréquence cardiaque ? | `analysis/archive/analysis/hep.py` | `hep.json` |
| Le modèle SDG (cœur → cerveau et cerveau → cœur, sympathique et vagal, 5 bandes) suit-il l'arousal noté ? Au-delà de la même série cardiaque décalée d'au moins 60 s ? | `analysis/archive/analysis/sdg.py` | `sdg.json` |
| Les exposants 1/f de l'EEG et du cœur covarient-ils entre personnes, d'un jour à l'autre, d'un bloc de 3 min à l'autre ? Ce couplage change-t-il avec l'arousal ? | `analysis/archive/analysis/exponents.py` | `exponents.json` |
| H1 se retrouve-t-il dans un jeu de données indépendant (FACED, 123 personnes, mêmes 28 extraits de films) ? | `analysis/faced.py` | `out/faced/faced.json` |
| Combien de tests au total, et lesquels résistent à une correction de Holm ? Un petit effet significatif est-il surestimé (erreurs de type M et S) ? | `analysis/multiplicity.py` | `multiplicity.json`, `multiplicity.csv` |

Chaque script se lance de la même façon, par exemple :

```bash
python analysis/archive/analysis/counter.py --sessions out/confirmation --split analysis/config/split_v1.json --out out/confirmation/counter.json
```

`analysis/multiplicity.py` ne refait aucun modèle : il relit les fichiers de résultats, et doit être
relancé après tout nouveau test (`--folder out/confirmation --out out/confirmation/multiplicity.json`).

La réplication sur FACED s'est lancée en deux temps, et son modèle une seule fois (le 12/11), une fois les 123
participants extraits. Les commandes, pour mémoire (le modèle ne se relance pas) :

```bash
python analysis/faced.py extract --data D:/FACED --out out/faced
python analysis/faced.py fit --out out/faced --habs out/confirmation --split analysis/config/split_v1.json
```

FACED vient de Chen et al. 2023 (Scientific Data 10, 740, doi:10.1038/s41597-023-02650-w ; données :
Synapse syn50614194, lues dans leur copie BIDS sur NEMAR, nm000112, licence CC-BY-4.0). Le script
applique la mesure figée et le modèle de H1 sans changement ; ses règles sont dans son en-tête.

## 6. Le code

```
extraction/
  split.py     découpage exploration / confirmation
  signals.py   lecture des BDF (EEG + ECG seulement, float32), battements, fréquence cardiaque
  trials.py    table des essais : temps relatifs au segment, notes, règles keep_eeg / keep_hr
  aperiodic.py exposant et offset (régression censurée ou FOOOF), indicateur musculaire, fuite cardiaque
  hep.py       potentiel évoqué cardiaque par essai et son substitut (fichiers <session>.hep.csv.gz)
  sdg.py       puissance EEG par bande, seconde par seconde, pour le modèle SDG (fichiers <session>.sdg.csv.gz)
  series.py    séries continues du cerveau (brut et nettoyé du battement) et du corps, pour les modèles d'alignement
  extract.py   mesures par session, écrites de façon atomique, reprise automatique
  batch.py     téléchargement par lots depuis Hugging Face, extraction, puis suppression des fichiers bruts
  peripheral.py respiration, conductance de la peau et pupille par essai (fichiers <session>.periph.csv.gz)
  extra.py     puissance d'oscillation au-dessus du fond 1/f, second exposant (fooof), clignements, saccades
               et dispersion du regard par essai (fichiers <session>.extra.csv.gz)
  clean.py     soustraction du modèle de battement (30 battements voisins, sans le battement corrigé)
  subset.py    tirage des 30 participants nettoyés
analysis/
  explore.py     choix du réglage, sans lire les notes
  clean_check.py vérification du nettoyage
  confirm.py     modèles mixtes de H1, H2, H3 et témoin des paires croisées
  respiration.py, multimodal.py, levels.py, checks.py, counter.py, extras.py, multiplicity.py
                 analyses exploratoires (section 5 bis)
  decode.py      prédiction de l'arousal noté sans fuite
  coupling.py    couplage cerveau → cœur et cœur → cerveau (heart_shape.py : forme de la réponse cardiaque)
  hep.py         potentiel évoqué cardiaque contre l'arousal noté
  sdg.py         modèle SDG de Candia-Rivera, écrit d'après les équations publiées, et son témoin décalé
  exponents.py   couplage des exposants 1/f de l'EEG et du cœur
  inputs.py      entrées des modèles d'alignement et de fusion (sans torch, partagées avec model/)
  align.py       alignement contrastif du cerveau et du cœur, et ses contrôles (torch)
  fusion.py      modèle multimodal de l'arousal et sa comparaison avec le modèle à deux signaux (torch)
  finetune.py    les notes améliorent-elles les encodeurs du modèle multimodal ? (torch)
  scalp.py       le modèle multimodal avec la puissance de chaque électrode (torch)
  pretrain.py    alignement entraîné sur plus d'enregistrements : sessions entières, exploration, BBBD (torch)
  pretrain_seeds.py  vérification du gain de cet alignement sur cinq nouvelles graines (torch)
  ensemble.py    la moyenne de cinq modèles multimodaux contre un seul
  threshold.py   un seuil de décision à la médiane de chaque personne, contre 0,5 pour tous
  longer.py      un alignement trois fois plus long, contre celui du modèle livré
  intersubject.py  un alignement des personnes sur la vidéo qu'elles partagent, en plus (CLISA)
  ranking.py     une régression sur l'ordre des notes, contre celle sur deux classes
  blend.py       la moyenne du modèle livré et de la régression sur les mesures par essai
  holdout.py     trois changements réunis, testés une seule fois sur les participants d'exploration
  variants.py    trois autres changements de l'alignement, testés un à un sur cinq graines (torch ; les
                 encodeurs s'entraînent sur la carte graphique si torch en voit une, sauf COR_DEVICE=cpu)
  heart_raw.py   le tracé du cœur de chaque session, relu des enregistrements (retéléchargés puis supprimés
                 lot par lot) et gardé en local dans out/ecg
  heart_encoder.py  un encodeur du cœur pré-entraîné et figé (HuBERT-ECG) à la place du nôtre, testé sur
                 cinq graines avec la règle de variants.py (torch, transformers)
  heart_tune.py  le même encodeur avec ses deux dernières couches réentraînées par l'alignement, après la
                 tête ; la sortie des couches gelées est gardée en local dans out/ecg_layers (torch,
                 transformers)
  body_encoders.py  des encodeurs pré-entraînés et figés pour tout le corps : le cœur comme dans
                 heart_encoder.py, la respiration et la peau par un encodeur général de séries
                 temporelles (Mantis) ; testé sur cinq graines avec la règle de variants.py (torch,
                 transformers, mantis-tsfm)
  body_tune.py   les mêmes encodeurs avec leurs deux dernières couches réentraînées par l'alignement, ou
                 avec des adaptateurs LoRA sur ces couches (--lora ; lora.py : les adaptateurs)
  negatives.py   les fenêtres qui se recouvrent retirées des négatifs, choisi dans une boucle interne
  bbbd.py        séries du jeu externe BBBD, calculées comme pour HABS
  figures.py     figures de l'article, tirées des fichiers de résultats
  faced.py       réplication de H1 sur le jeu de données FACED (extraction et modèle)
analysis/config/        découpage, réglages figés, sous-ensemble nettoyé
model/       modèle livrable de l'arousal noté : entraînement, prédiction des participants mis à part
               (fusion.py et train_fusion.py : le modèle multimodal ; model.py et train.py : le repli à deux
               signaux ; la prédiction n'a pas besoin de torch, qui ne sert qu'à l'entraînement ; elle calcule les
               mesures par essai avec extraction/, comme les tables d'entraînement)
process.py     point d'entrée de la plateforme HABS (prédiction par défaut, extraction sur demande)
```

Lancer les tests :

```bash
VIRTUAL_ENV=.venv uv pip install -r requirements.txt -r requirements-dev.txt
VIRTUAL_ENV=.venv uv pip install --no-deps -r requirements-mantis.txt
.venv/Scripts/python -m pytest
```

La seconde ligne n'est utile qu'aux scripts des encodeurs pré-entraînés du corps : sans `--no-deps`, Mantis
demanderait pandas 2 alors que `requirements.txt` fixe pandas 3. La suite dure 12 à 15 minutes. Les tests
s'entraînent toujours sur le processeur (`tests/conftest.py`) : deux entraînements sur la carte graphique ne
donnent pas exactement les mêmes nombres. Les analyses, elles, utilisent la carte graphique si torch en voit
une (`COR_DEVICE=cpu` pour l'éviter) ; n'en lancer qu'une à la fois.

Extraire l'ensemble de confirmation en local (il faut l'accès Hugging Face) :

```bash
python -m extraction.batch --split analysis/config/split_v1.json --subset confirmation --settings analysis/config/settings_v1.json --clean-subset analysis/config/clean_subset_v1.json --batch 6 --out out/confirmation --data data --workers 3
```

Ajouter les mesures périphériques aux sessions déjà extraites : même commande, sans `--clean-subset`,
avec `--peripheral-only`. Ajouter les mesures d'oscillations et de mouvements des yeux : de même, avec
`--extras-only` (plusieurs heures : tout est retéléchargé, puis supprimé lot par lot). De même, `--hep-only`
écrit les fichiers du potentiel évoqué cardiaque, `--sdg-only` les séries du modèle SDG et `--series-only`
les séries continues du cerveau et du corps (environ 1 h
chacune). Ces passes sont exclusives, n'écrivent que leurs propres fichiers et ne touchent pas aux tables
du lancement unique. Une passe interrompue (coupure réseau) se relance telle quelle : elle ne refait que
les sessions manquantes.

## 7. Règles d'équipe

- **Ne jamais commiter `data/` ni `out/`** : ce sont des données ou des mesures par personne. Les
  conditions d'accès interdisent de les redistribuer et imposent de les supprimer à la fin du projet.
- Chacun fait sa propre demande d'accès au dataset sur Hugging Face.
- Ne pas modifier `analysis/config/settings_v1.json`, `analysis/config/split_v1.json` ni `analysis/config/clean_subset_v1.json` :
  ils sont figés.
- Ne pas modifier `extraction/` pendant une extraction en cours : les tables seraient produites par deux versions
  du code.
- **BBBD doit être cité à chaque usage** : Madsen, Kuppa, Parra (2025), bioRxiv, doi:10.1101/2025.04.29.651259 ; données : Zenodo, doi:10.5281/zenodo.19241964 (CC-BY-4.0). Ses fichiers restent hors du dépôt. Il n'entre pas dans le modèle livré.
- **HuBERT-ECG doit être cité à chaque usage** : Coppola et al. (2024), medRxiv, doi:10.1101/2024.11.14.24317328 ; poids : `Edoardo-BS/hubert-ecg-base` sur Hugging Face (CC BY-NC 4.0, usage non commercial). Les poids (`out/hubert_ecg`), les tracés (`out/ecg`) et leurs représentations (`out/ecg_emb`, `out/ecg_layers`) restent hors du dépôt et sont supprimés avec les données. Il n'entre pas dans le modèle livré.
- **Mantis doit être cité à chaque usage** : Feofanov et al. (2025), arXiv:2502.15637 ; poids : `paris-noah/Mantis-8M` sur Hugging Face (Apache-2.0) ; paquet `mantis-tsfm`. Les poids (`out/mantis`) restent hors du dépôt. Il n'entre pas dans le modèle livré.
- **FACED doit être cité à chaque usage** (script, résultat, figure, article, diapositive) : Chen et al.
  2023 et le dépôt Synapse syn50614194. Ses fichiers restent hors du dépôt, ne sont jamais commités, et
  ne sont jamais mélangés aux enregistrements de HABS : c'est une réplication à part.
- La clé d'équipe est dans `.github/workflows/submit.yml` ; le lien de résultats Azure, lui, est un
  secret et ne doit jamais être commité.

## 8. Limites connues, à dire dans l'article

- Le découpage mélange les 5 cohortes, alors qu'une même personne peut avoir plusieurs identifiants
  d'une cohorte à l'autre.
- Le nettoyage cardiaque retire aussi l'activité cérébrale calée sur le battement (potentiel évoqué
  cardiaque).
- Les sessions dont le fichier indique 998 ou 999 Hz sont exclues (environ 2 %).
- Exclusions cardiaques ajoutées avant le lancement : sessions avec plus de 10 % de battements rejetés,
  essais avec une variation de plus de 20 bpm ou trop peu de battements.

- Les mesures des yeux viennent de l'oculomètre (regard à environ 150-200 Hz selon la session, en pixels
  d'écran) : les saccades ordinaires sont détectées, pas les microsaccades, et il n'y a pas
  d'électro-oculogramme. Les clignements sont des « événements de type clignement » (la pupille rétrécit
  brusquement, sans perte d'échantillon), probablement sous-comptés.
- Le contrôle (c) de H2, les 20 électrodes les moins contaminées, n'a pas pu être fait : les tables ne
  contiennent que des moyennes par région.
- Erratum à signaler dans l'article : le champ `n_sessions_ecg_not_ok` du fichier de résultats du
  lancement unique est faux, parce que les fichiers périphériques avaient été lus comme des sessions. Les
  essais utilisés, les estimations et les décisions n'en sont pas affectés ; la lecture est corrigée
  depuis le commit `8fb2afc`.
- **Les vidéos sont personnalisées** (briefing technique des organisateurs) : avant l'enregistrement,
  chaque participant associe des thèmes à des émotions, et ses vidéos sont choisies d'après ces
  associations (99 vidéos personnalisées et 9 neutres communes, 108 au plus). Les spectateurs d'une vidéo
  ne sont donc pas tirés au hasard : ce sont surtout des personnes qui associaient déjà ce thème à une
  émotion. Dans l'ensemble de confirmation, une vidéo est vue par 13 à 200 participants (médiane 76, soit
  30 %), et 6 vidéos par moins de 20. Conséquences : l'effet fixe vidéo compare une personne à des
  spectateurs présélectionnés comme elle, et les analyses « au niveau de la vidéo » moyennent des groupes
  de spectateurs différents d'une vidéo à l'autre.
- Le format des notes dépend de la cohorte (nombres entiers dans la cohorte 1, échelle continue ensuite).
  Les notes sont centrées par personne, mais c'est une raison de regarder les cohortes séparément.
- Les organisateurs préviennent que l'alignement entre signaux n'est pas garanti à l'échantillon près.
  Nos mesures portent sur des fenêtres de 5 à 10 s et n'en dépendent pas.
- Hors de portée de ces données : une inattention brève limitée à une seule vidéo, et le sens de la
  causalité entre l'exposant et la note.
- **Modèle SDG** : ses fenêtres de 15 s dépassent nos vidéos de 10 s, donc la valeur d'un essai inclut le
  début de l'écran de notation. Sa régression cœur → cerveau n'a pas de constante et son sens cerveau → cœur
  est un rapport à la puissance EEG : les deux dépendent du niveau de la puissance, d'où le témoin décalé.
  Le code des auteurs est sous licence GPL ; le nôtre est écrit d'après les équations publiées, sans le
  copier. La fonction de nettoyage appelée par leur code n'est pas publiée, et nous n'en ajoutons pas.
- **Variantes du modèle multimodal** : une vingtaine de changements ont été testés sur les mêmes essais de
  confirmation, dont treize variantes de l'alignement sur cinq graines. Un écart proche du seuil peut venir du
  hasard. Les graines du modèle de référence ont été entraînées sur le processeur, celles des variantes
  récentes sur la carte graphique, qui n'est pas exactement reproductible.
- **Encodeurs pré-entraînés** : HuBERT-ECG a été entraîné sur 12 dérivations cliniques, nous en avons une ;
  son filtrage et la mise à l'échelle de ses segments sont une hypothèse tirée de l'article. Ses poids sont
  sous licence non commerciale.
- **Exposant cardiaque** : mesuré entre 0,02 et 0,15 Hz pour être atteignable sur 3 minutes, alors que la
  littérature classique le mesure souvent sous 0,04 Hz. L'âge n'est pas dans le modèle prévu ; il n'a été
  regardé qu'après coup.

## 9. Où l'aide est la bienvenue

Les pistes de suite et leur état sont dans `docs/journal/PISTES_SUITE.md`. Par ordre de priorité :

1. **Socle de robustesse** : seuil d'équivalence, test d'équivalence et courbe de spécification pour H1 et
   H3 (2 à 3 jours).
2. **Mise en commun** des résultats cerveau-cœur (couplage entre essais, HEP, SDG, exposants 1/f) dans
   l'article, avec l'inventaire des tests de `analysis/multiplicity.py`.
3. **Fusion de la branche `confirmation` dans `main`**, poussée le 15/11, sur accord de l'équipe.

Le potentiel évoqué cardiaque, le modèle SDG et le couplage des exposants 1/f sont faits (section 5 bis).
Le modèle livré n'a pas changé depuis le 14/11, mais sa prédiction est plus longue qu'au 13/11.

Ces pistes sont exploratoires : le lancement unique de H1 à H3 est fait, elles peuvent commencer, et se présentent comme telles.
Autres besoins : mise en commun avec l'analyse d'Iliane, figures, article (2 à 5 pages, au moins 2 figures) et présentation.

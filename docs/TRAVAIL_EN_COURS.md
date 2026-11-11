# Cor Loquitur — état du travail (11 novembre 2026)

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
| H1b | …davantage qu'avec la valence | Différence des tailles d'effet (|β arousal| − |β valence|), IC 95 % au-dessus de 0 |
| H2 | L'effet de H1 survit au contrôle de l'artefact cardiaque | Même sens et IC excluant 0 dans les deux contrôles (nettoyage de 30 participants ; covariables fuite et fréquence cardiaque) |
| H3 | Exposant EEG et réponse cardiaque covarient au-delà de la vidéo regardée | IC excluant 0 **et** dépassement du témoin « même vidéo, autre personne » (p < 0,05) |

H4 (1/f cardiaque sur des regroupements d'essais) et H5 (prédiction de l'arousal) sont secondaires et
ne sont pas encore codées.

## 4. Démarche : exploration, puis confirmation

Les participants sont séparés une fois pour toutes (`config/split_v1.json`, tiré au hasard par cohorte) :

- **Exploration (63 participants)** : sert à choisir les réglages. Les 8 participants regardés pendant
  le pilote y sont placés d'office.
- **Confirmation (253 participants)** : les hypothèses y sont testées **une seule fois**, avec le code
  et les réglages figés avant de regarder le moindre résultat.

**Ne jamais lancer d'analyse exploratoire sur l'ensemble de confirmation.** Toute analyse ajoutée après
le lancement doit être présentée comme exploratoire.

## 5. Ce qui est fait

| Étape | État | Où |
|---|---|---|
| État de l'art | Fait | `docs/ETAT_DE_L_ART.md` |
| Second état de l'art : pistes après H1-H3 | Fait | `docs/PISTES_SUITE.md` |
| Extraction des mesures par essai | Fait, testé | `cor/` |
| Choix du réglage EEG, à l'aveugle des notes | Fait | `analysis/explore.py`, `config/settings_v1.json` |
| Nettoyage cardiaque | Fait, vérifié sur 4 sessions | `cor/clean.py`, `analysis/clean_check.py` |
| Code de confirmation (H1 à H3) | Fait, testé sur simulations | `analysis/confirm.py` |
| Extraction de la confirmation | Faite : 418 sessions sur 425 (7 exclues à 998/999 Hz), dont 50 nettoyées | en local, `out/` |
| Mesures périphériques par essai (respiration, conductance de la peau, pupille) | Faites pour les 418 sessions, dans des fichiers à part | `cor/peripheral.py` |
| Règles de décision et d'exclusion | Figées le 11/11, avant tout résultat | `analysis/confirm.py` |
| Lancement unique des tests | Fait le 11/11, code figé au commit `faa3815` | résultats en local, non commités |
| Figures, article, présentation | À faire | |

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

## 6. Le code

```
cor/
  split.py     découpage exploration / confirmation
  signals.py   lecture des BDF (EEG + ECG seulement, float32), battements, fréquence cardiaque
  trials.py    table des essais : temps relatifs au segment, notes, règles keep_eeg / keep_hr
  aperiodic.py exposant et offset (régression censurée ou FOOOF), indicateur musculaire, fuite cardiaque
  extract.py   mesures par session, écrites de façon atomique, reprise automatique
  batch.py     téléchargement par lots depuis Hugging Face, extraction, puis suppression des fichiers bruts
  peripheral.py respiration, conductance de la peau et pupille par essai (fichiers <session>.periph.csv.gz)
  clean.py     soustraction du modèle de battement (30 battements voisins, sans le battement corrigé)
  subset.py    tirage des 30 participants nettoyés
analysis/
  explore.py     choix du réglage, sans lire les notes
  clean_check.py vérification du nettoyage
  confirm.py     modèles mixtes de H1, H2, H3 et témoin des paires croisées
config/        découpage, réglages figés, sous-ensemble nettoyé
process.py     point d'entrée de la plateforme HABS (extraction)
```

Lancer les tests :

```bash
VIRTUAL_ENV=.venv uv pip install -r requirements.txt -r requirements-dev.txt
.venv/Scripts/python -m pytest
```

Extraire l'ensemble de confirmation en local (il faut l'accès Hugging Face) :

```bash
python -m cor.batch --split config/split_v1.json --subset confirmation --settings config/settings_v1.json --clean-subset config/clean_subset_v1.json --batch 6 --out out/confirmation --data data --workers 3
```

Ajouter les mesures périphériques aux sessions déjà extraites : même commande, avec `--peripheral-only`.

## 7. Règles d'équipe

- **Ne jamais commiter `data/` ni `out/`** : ce sont des données ou des mesures par personne. Les
  conditions d'accès interdisent de les redistribuer et imposent de les supprimer à la fin du projet.
- Chacun fait sa propre demande d'accès au dataset sur Hugging Face.
- Ne pas modifier `config/settings_v1.json`, `config/split_v1.json` ni `config/clean_subset_v1.json` :
  ils sont figés.
- Ne pas modifier `cor/` pendant une extraction en cours : les tables seraient produites par deux versions
  du code.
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

## 9. Où l'aide est la bienvenue

Les pistes de suite sont classées et détaillées dans `docs/PISTES_SUITE.md`. Par ordre de priorité :

1. **Respiration** comme facteur de confusion de H1 à H3 (l'exposant EEG suit le cycle respiratoire) : environ 3 jours. Les mesures par essai sont déjà extraites.
2. **Modèle multimodal** : l'exposant EEG apporte-t-il quelque chose au-delà de la pupille, de la conductance de la peau, du rythme cardiaque et de la respiration ? Environ 5 jours.
3. **Décodage sans fuite** de l'arousal : apériodique contre puissance par bande, validé sur personnes et vidéos gardées à part. Environ 3 jours.
4. **Dynamique au cours de la vidéo** (début, plateau, fin), à partir des colonnes déjà extraites : environ 2 jours.

Ces pistes sont exploratoires : le lancement unique de H1 à H3 est fait, elles peuvent commencer, et se présentent comme telles.
Autres besoins : mise en commun avec l'analyse d'Iliane, figures, article (2 à 5 pages, au moins 2 figures) et présentation.

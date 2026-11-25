# Améliorations proposées avant la remise

Écrit le 17 novembre 2026. Ce document ne contient aucun résultat. Toutes les analyses proposées ici viennent après le lancement unique du 11/11 : elles sont **exploratoires** et se présentent comme telles. Pour chacune, la règle de décision est écrite ici, avant de regarder le résultat, et ses tests vont dans `analysis/multiplicity.py`.

## Synthèse

| # | Amélioration | Ce qu'elle protège | Coût | Priorité |
|---|---|---|---|---|
| 1 | Contrôle « sans revisionnages » de H1 et H3 | Les deux résultats principaux | 0,5 jour | **Haute** |
| 2 | Vérifier l'effet du filtrage de PREPROCESSED | Le modèle livré et `decode.py` | 1 jour | **Haute** pour le modèle livré |
| 3 | Présenter chaque nul avec son intervalle et son verdict | La lecture de tous les résultats négatifs | 1 jour (avec le socle de robustesse) | **Haute** |
| 4 | Corriger les corrélations pour la fidélité de la mesure | L'interprétation de H1 et H3 | 0,5 jour | Moyenne |
| 5 | Le stimulus dans le modèle livré, si le règlement le permet | Le score du modèle livré | 0,5 jour + question aux organisateurs | Moyenne |

## 1. Les revisionnages

**Pourquoi.** `DATASET.md` signale qu'un même clip peut être montré plusieurs fois. Revoir une vidéo émousse la réaction émotionnelle (habituation), et un essai revu n'a pas le même statut qu'une première vision. Si une part des essais de confirmation sont des revisionnages, H1 et H3 pourraient en dépendre, dans un sens ou dans l'autre.

**Ce qui est prêt.** `analysis/archive/analysis/repeats.py` lit `labels_train.csv` et écrit, pour chaque essai, le rang de la vision de ce clip par cette personne (`view_rank`, `is_repeat`), ainsi que des comptes par sous-ensemble du découpage :

```bash
python analysis/archive/analysis/repeats.py --data data --split analysis/config/split_v1.json --out out/repeats
```

L'ordre est déduit du jour, puis de `video_presentation_order`, puis de `start_marker`. Quand un clip est revu le même jour sans ordre enregistré, l'essai est signalé (`order_known = False`) : les tables de session, qui contiennent les temps de début, donnent alors l'ordre exact.

**À faire.** Joindre `out/repeats/viewing_ranks.csv` aux tables de session (clés `participant_id`, `day`, `start_marker` = `marker`, `video`), puis relancer les modèles de H1 et H3 :
- (a) sans les essais revus ;
- (b) avec l'interaction arousal × revisionnage (l'effet diminue-t-il à la seconde vision ?).

**Règle.** H1 et H3 sont robustes aux revisionnages si (a) donne le même signe avec un IC 95 % excluant 0. (b) est descriptif : rapporter l'interaction et son intervalle.

## 2. Le filtrage de PREPROCESSED

**Pourquoi.** Les données PREPROCESSED ont été filtrées, probablement avec des filtres à phase nulle, qui utilisent aussi le signal **postérieur** à chaque instant. Deux conséquences possibles :
- pour **H1 et H3**, l'activité de l'écran de notation, qui suit la vidéo, peut déborder dans la fin de la fenêtre de 0 à 10 s, d'autant plus que la fréquence de coupure basse est faible ;
- pour le **modèle livré**, qui prédit un essai à partir de sa seule fenêtre, une partie de l'information viendrait d'après l'essai, ce qu'un appareil en temps réel ne verrait pas.

**À faire.** Sur les participants d'exploration seulement :
1. chercher dans `docs/Dataset_Paper.pdf` le filtrage appliqué (type, coupures, phase nulle ou non) ;
2. recalculer l'exposant de la fenêtre 0–10 s depuis CURATED avec un filtre **causal** (par exemple `scipy.signal.sosfilt`), et le comparer à celui de PREPROCESSED ;
3. recalculer H1 en excluant la dernière seconde de la fenêtre (0–9 s), ce qui éloigne la mesure de l'écran de notation.

**Règle.** Le filtrage est sans conséquence si la corrélation entre les deux exposants dépasse 0,9 sur les essais d'exploration, et si H1 sur 0–9 s garde son signe avec un IC excluant 0. Sinon, le dire comme limite, et livrer un modèle calculé sur CURATED filtré causalement.

## 3. Présenter clairement chaque résultat nul

**Pourquoi.** Un nul bien étayé vaut un résultat positif, mais seulement s'il distingue « pas d'effet » de « pas assez de données pour conclure ». C'est l'objet du socle de robustesse de `docs/journal/PISTES_SUITE.md` (section 3), encore à faire.

**À faire.** Pour chaque nul (réplication FACED, H1b, potentiel évoqué cardiaque, modèle SDG, décodage, couplage par blocs de 3 min), une même ligne de tableau :

| Analyse | Estimation | IC 95 % | Seuil d'effet minimal | TOST | Facteur de Bayes | Verdict |
|---|---|---|---|---|---|---|

Verdict à trois issues : **effet**, **équivalent à zéro**, ou **non concluant**.

**Règle.** Le seuil d'effet minimal est fixé maintenant, avant ce tableau, avec les ancres de `PISTES_SUITE.md` (|r| = 0,1 ou dz = 0,2 intra-personne ; 2 à 3 points d'AUC pour le décodage), et l'article précise qu'il a été fixé après l'ouverture des résultats confirmatoires.

## 4. Corriger pour la fidélité de la mesure

**Pourquoi.** La fidélité de l'exposant sur un essai entier vaut environ 0,39 (Spearman-Brown, `TRAVAIL_EN_COURS.md`). Toute association par essai est donc fortement atténuée : un petit β ne veut pas dire un petit lien réel.

**À faire.** Rapporter, à côté des effets standardisés de H1 et H3, leur valeur corrigée de l'atténuation (division par la racine de la fidélité), avec la même correction appliquée aux bornes de l'intervalle. Le compléter par l'injection d'un effet connu (socle de robustesse), qui chiffre directement ce que la mesure permet de détecter.

**Règle.** Descriptif : présenter la valeur corrigée comme un ordre de grandeur, jamais à la place de l'estimation brute.

## 5. Le stimulus dans le modèle livré

**Pourquoi.** Connaître la vidéo prédit l'arousal bien mieux que tous les signaux (0,70 contre 0,53 à 0,56 dans `decode.py`). Les lignes des 29 participants mis à part montrent le nom de la vidéo. Le modèle livré n'utilise pas cette information, ce qui est un choix défendable, mais qui laisse peut-être un écart important de score.

**À faire.**
1. Demander aux organisateurs si le modèle livré est noté, et s'il peut utiliser l'identité ou le contenu de la vidéo.
2. Si oui, livrer deux versions clairement séparées : **signaux seuls** (l'actuelle) et **signaux + stimulus**, où le stimulus est l'arousal moyen du clip sur les participants d'entraînement, ou, pour une vidéo jamais vue, l'arousal prédit par son contenu (module `stimulus`, question Q1).

**Règle.** La version « signaux + stimulus » ne remplace le modèle livré que si elle améliore l'exactitude équilibrée sur les participants d'exploration, avec un IC de l'écart excluant 0, testée une seule fois.

## Ce qu'il ne faut pas faire

- Relancer les variantes du modèle multimodal : la liste est close depuis le 16/11.
- Choisir le seuil d'effet minimal en regardant le tableau des nuls.
- Présenter une analyse de ce document comme confirmatoire.

# Le fil rouge du projet, pour l'article et la vidéo

*Cor Loquitur, 25 novembre 2026. Une page pour raconter le projet d'une seule voix, dans l'article, le
résumé PDF et la vidéo de 10 minutes. Chaque chiffre vient de `docs/RESULTATS.md` ou de
`analysis/reproduce/`.*

## Le fil en un paragraphe

Une note d'arousal se coupe en deux parts : **la part de la vidéo**, ce qu'elle fait ressentir à tout le
monde, et **la part de la personne**, son écart à ce consensus. Tout le projet répond à une seule question :
*qu'est-ce qui lit quelle part ?* Le contenu d'une vidéo fixe sa part (r = 0,66 sur des thèmes jamais vus).
Le corps et notre modèle lisent cette part, très peu celle de la personne. Le cerveau ne lit presque rien
directement (H1, petit et non répliqué), mais il bouge avec le cœur à l'intérieur de chaque personne, au-delà
de ce que la vidéo impose (H3) : le seul lien vraiment personnel que nous trouvons. Mais ce co-mouvement
ne porte pas la part de la personne (exploratoire) : elle échappe à tous nos signaux, couplage compris.
Un test d'équivalence le borne : s'il existe, cet effet est sous r = 0,03, moitié moins que ce que lit le modèle.

## Ce que le projet apporte (à dire partout)

- **La rigueur** : hypothèses gelées, testées une fois, échec de réplication (FACED) montré.
- **Une référence à exiger** : l'identité de la vidéo donne 0,70, la physiologie 0,57. Sans elle,
  reconnaître le clip peut passer pour lire l'émotion.
- **Un budget mesuré** : hasard 0,5, modèle 0,57, vidéo 0,70, plafond 0,75. On sait où est l'information.
- **Un usage concret** : prédire l'intensité d'un clip par son contenu (r = 0,66) aide à choisir des stimuli.
- **La physiologie d'une foule note la vidéo** (exploratoire) : 20 corps moyennés, r = 0,56 avec la note
  des autres ; 20 à 30 corps valent une note humaine. Vaut pour ces vidéos, pas pour des vidéos inédites.
- **Du code réutilisable** (MIT, testé) : fits 1/f, nettoyage cardiaque, extraction par essai.

**Précaution sur H3** : il n'est pas contrôlé pour le muscle. Dans un test exploratoire du couplage,
retirer l'EMG en enlève l'essentiel (`RESULTATS.md`, section 6). Ne pas le présenter sans cette nuance.

**Perspective (hypothèse, pas résultat)** : la part de la personne vient sans doute de son histoire.
- **Théorie** : le vécu entraîne le cerveau à prédire, comme un modèle appris (Seth 2013 ; Barrett 2017).
- **Preuves** : les souvenirs personnels renforcent l'émotion d'une vidéo et aident à la prédire (Dudzik
  2020) ; un trait change la réponse cérébrale au même récit, dans des réseaux précis (Finn 2018).
- **Pourquoi notre modèle la rate** : chaque corps réagit à sa façon (Lacey ; Hoemann 2020), et même la
  façon de noter l'arousal dépend de la perception du cœur (Barrett 2004). Un modèle entraîné sur d'autres
  apprend ce qui est commun : la part du clip.
- **À mesurer** : traits, détection du battement cardiaque, familiarité et souvenirs liés à chaque clip.
  HABS n'a que l'âge et le genre. La moitié de cette part est aussi du bruit de notation.

Sources : `ETAT_DE_L_ART.md`, section 12.

## Les figures, dans l'ordre du récit

Toutes sont dans `analysis/reproduce/figures/` et se redessinent avec `python analysis/reproduce/figures.py`.
Elles sont nommées par leur fichier, car le README principal et `analysis/reproduce/README.md` ne les
numérotent pas de la même façon.

1. `hypotheses.png` : H1 et ses contrôles cardiaques, FACED, H3 contre son nul.
2. `score.png` : le modèle, 0,567 / 0,565, entre le hasard, la vidéo (0,697) et le plafond (0,75).
3. `two_parts.png` : chaque signal et le modèle sur les deux parts. C'est la figure du fil.
4. `shared_personal.png` (en réserve) : la même conclusion pour le modèle, sur les deux séries de graines.

## Plan de l'article

| Section | Ce qu'elle dit | Chiffres |
|---|---|---|
| Introduction | La question, les deux parts | 316 personnes, 10 s par vidéo |
| Méthode | Deux groupes jamais mêlés, une règle avant chaque calcul | 63 exploration, 253 confirmation, 44 changements testés |
| H1 à H3 | Le cerveau suit à peine l'arousal ; il suit le cœur, personnellement | H1 β = +0,0049 ; H3 β = +0,0050 par bpm, p = 3 × 10⁻⁶ |
| Le modèle | Prédire des personnes jamais vues, modestement | 0,567 / 0,565 ; vidéo 0,697 ; plafond 0,75 |
| Le stimulus | Ce que la vidéo montre fixe sa part | r = 0,66 ; CLIP sans entraînement r = 0,78 |
| Les deux parts | Le corps et le modèle lisent la part de la vidéo | modèle +0,19 contre +0,04 ; définitions d'accord à 0,96 |
| Limites | Bruit de l'exposant, yeux retirés, cohortes, H3 non contrôlé pour le muscle | fidélité de l'exposant ≈ 0,24 |
| Perspectives | La part de la personne, trace de son histoire ; mesurer ce vécu | âge et genre seulement dans les données |

## Minutage de la vidéo (10 minutes)

| Temps | Contenu | Support |
|---|---|---|
| 0:00 – 1:00 | La question et les deux parts, sur un exemple de vidéo | une note coupée en deux |
| 1:00 – 3:00 | H1 à H3 : le cerveau, le cœur, la réplication | `hypotheses.png` |
| 3:00 – 5:00 | Le modèle livré et sa règle des deux séries de graines | `score.png` |
| 5:00 – 7:00 | Le stimulus : ce que montre la vidéo | chiffres du module stimulus |
| 7:00 – 9:00 | Les deux parts : qui lit quoi | `two_parts.png` |
| 9:00 – 10:00 | Ce que le projet apporte, et les limites | le budget 0,5 → 0,57 → 0,70 → 0,75 |

## Les mots à garder partout

- **la part de la vidéo** / **la part de la personne** (en anglais : *the clip's part* / *the person's part*) ;
- **exploratoire** pour tout ce qui suit le 11 novembre, **confirmatoire** pour H1 à H3 ;
- **jamais une entrée** pour la vidéo et, depuis le 25 novembre, pour les yeux.

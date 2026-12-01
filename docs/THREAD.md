# The project's common thread, for the article and the video

*Cor Loquitur, 25 November 2026. One page to tell the project with a single voice, in the article, the
PDF summary and the 10-minute video. Every figure comes from `docs/RESULTS.md` or from
`analysis/reproduce/`.*

## The thread in one paragraph

An arousal rating splits into two parts: **the clip's part**, what the clip makes everyone feel, and
**the person's part**, their deviation from that consensus. The whole project answers one question:
*what reads which part?* The content of a clip sets its part (r = 0.66 on themes never seen). The body
and our model read that part, and very little of the person's. The brain reads almost nothing directly
(H1, small and not replicated), but it moves with the heart within each person, beyond what the clip
imposes (H3): the only truly personal link we find. Yet this co-movement does not carry the person's part
(exploratory): it escapes all our signals, coupling included. An equivalence test bounds it: if it exists,
this effect is below r = 0.03, half of what the model reads.

## What the project brings (to say everywhere)

- **Rigour**: frozen hypotheses, tested once, a failed replication (FACED) shown.
- **A reference to demand**: the clip's identity gives 0.70, physiology 0.57. Without it, recognising the
  clip can pass for reading the emotion.
- **A measured budget**: chance 0.5, model 0.57, video 0.70, ceiling 0.75. We know where the information is.
- **A concrete use**: predicting a clip's intensity from its content (r = 0.66) helps choose stimuli.
- **A crowd's physiology rates the clip** (exploratory): 20 bodies averaged, r = 0.56 with the others'
  rating; 20 to 30 bodies are worth one human rating. Holds for these clips, not for new ones.
- **Reusable code** (MIT, tested): 1/f fits, cardiac cleaning, per-trial extraction.

**Caution on H3**: it is not controlled for muscle. In an exploratory test of the coupling, removing the
EMG takes away most of it (`RESULTS.md`, section 6). Do not present it without this nuance.

**Outlook (hypothesis, not result)**: the person's part probably comes from their history.
- **Theory**: experience trains the brain to predict, like a learned model (Seth 2013; Barrett 2017).
- **Evidence**: personal memories strengthen the emotion of a clip and help predict it (Dudzik 2020); a
  trait changes the brain's response to the same story, in specific networks (Finn 2018).
- **Why our model misses it**: each body reacts in its own way (Lacey; Hoemann 2020), and even how one
  rates arousal depends on how well one perceives one's heart (Barrett 2004). A model trained on others
  learns what is shared: the clip's part.
- **To measure**: traits, heartbeat detection, familiarity and memories tied to each clip. HABS has only
  age and gender. Half of this part is also rating noise.

Sources: `STATE_OF_THE_ART.md`, section 12.

## The figures, in the order of the story

All are in `analysis/reproduce/figures/` and are redrawn by `python analysis/reproduce/figures.py`.
They are named by their file, because the main README and `analysis/reproduce/README.md` do not number
them the same way.

1. `hypotheses.png`: H1 and its cardiac controls, FACED, H3 against its null.
2. `score.png`: the model and its six members, 0.574 (mean over five seeds), between chance, the video (0.697) and the ceiling (0.75).
3. `two_parts.png`: each signal and the model on the two parts. This is the thread's figure.
4. `shared_personal.png` (in reserve): the same conclusion for the model alone.
5. `architecture.png` and `architecture_compact.png`: the delivered model (`docs/MODEL_ARCHITECTURE.md`).

## Outline of the article

| Section | What it says | Figures |
|---|---|---|
| Introduction | The question, the two parts | 316 people, 10 s per clip |
| Method | Two groups never mixed, a rule before each computation | 63 exploration, 253 confirmation, 44 changes tested |
| H1 to H3 | The brain barely follows arousal; it follows the heart, personally | H1 β = +0.0049; H3 β = +0.0050 per bpm, p = 3 × 10⁻⁶ |
| The model | Predicting people never seen, modestly | 0.574; video 0.697; ceiling 0.75 |
| The stimulus | What the clip shows sets its part | r = 0.66; CLIP without training r = 0.78 |
| The two parts | The body and the model read the clip's part | model +0.19 against +0.04; definitions agree at 0.96 |
| Limitations | Exponent noise, eyes removed, cohorts, H3 not controlled for muscle | exponent reliability ≈ 0.24 |
| Outlook | The person's part, a trace of their history; measuring that experience | only age and gender in the data |

## Timing of the video (10 minutes)

| Time | Content | Support |
|---|---|---|
| 0:00 – 1:00 | The question and the two parts, on an example clip | a rating cut in two |
| 1:00 – 3:00 | H1 to H3: the brain, the heart, the replication | `hypotheses.png` |
| 3:00 – 5:00 | The delivered model and its rule of two seed series | `score.png`, `architecture_compact.png` |
| 5:00 – 7:00 | The stimulus: what the clip shows | figures of the stimulus module |
| 7:00 – 9:00 | The two parts: who reads what | `two_parts.png` |
| 9:00 – 10:00 | What the project brings, and the limitations | the budget 0.5 → 0.57 → 0.70 → 0.75 |

## Words to keep everywhere

- **the clip's part** / **the person's part**;
- **exploratory** for everything after 11 November, **confirmatory** for H1 to H3;
- **never an input** for the video and, since 25 November, for the eyes.

# State of the art: arousal, aperiodic dynamics of the brain and the heart, and their coupling

*Cor Loquitur. Written from 7 to 12 November 2026, completed on 24 and 25 November. The searches are not
systematic. The reading level of each source is given: "text" (read), "partial", "abstract",
"snippet" (search-engine text) or "preprint" (not peer reviewed). Our results are in `docs/RESULTS.md`;
`coupling.py`, `counter.py` and `exponents.py` are in `analysis/archive/analysis/` at the git tag `archive-2026-11-28`.*

## Summary

- **The question.** Does emotional arousal change the aperiodic (1/f) dynamics of the brain and of the
  heart together? And how does each organ predict the other?
- **The EEG exponent and rated arousal.** Only one study tests this link trial by trial: Borah et al. 2025,
  on DEAP. It finds that more arousal gives a steeper spectrum, but the effect is weak and marginal. This
  direction contradicts the dominant reading, "more arousal, flatter spectrum", established between very
  distant states (waking, sleep, anaesthesia).
- **The heart over 10 s.** No cardiac 1/f scaling measure is validated on 14 beats. Per trial, we stick to
  heart rate and its shape; cardiac 1/f needs pooling or the whole session.
- **Brain–heart coupling under emotion** is reported by the Pisa–Milan group, without independent
  replication:
  - Candia-Rivera 2022: the heart precedes the cortical response, and this link follows arousal;
  - Catrambone 2026: the heart → aperiodic EEG link is strengthened under emotional video (abstract only).
- **The main pitfalls**: the heart's electrical field in the EEG, muscle, eyes, breathing, and the video
  content shared by all viewers.
- **Predicting rated arousal in people never seen** gives a score close to chance in the rigorous
  literature.

## 1. Question and definitions

| Term | Meaning used | Risk |
|---|---|---|
| Arousal | Rating given after the video, 1 to 9, from calm to excited | Mostly summarises the peak and the end (section 6) |
| Aperiodic EEG | Spectrum in 1/f^χ: exponent χ, offset | Depends on the fitting band |
| Aperiodic cardiac | (a) scaling of the RR series (DFA, spectral slope); (b) spectral slope of the ECG wave | Two different objects; (b) serves the artefact control |
| Joint | Within-person covariation, or prediction and direction from one organ to the other | Our H3 targets covariation; `coupling.py`, prediction |

**Sign convention**: χ is positive. A higher χ gives a steeper spectrum.

## 2. The EEG exponent

### 2.1 The measure

- **Stability.** The exponent is stable over several minutes: ICC of 0.64 to 0.73 over 5 min
  ([McKeown 2024, partial](https://pmc.ncbi.nlm.nih.gov/articles/PMC10793580/)). No one has validated it on
  a single trial.
  - Peak-free regressions reach a reliability of 0.90 with 30 to 40 epochs of 1 s at rest
    ([Kałamała 2026, partial](https://pmc.ncbi.nlm.nih.gov/articles/PMC13000880/)).
  - Our Spearman–Brown estimate at 10 s is about 0.7. It is an order of magnitude, not a published
    result.
- **The band changes the result.** An example from Gerster et al. gives, depending on the upper bound,
  exponents from 1.97 to 0.70 ([Gerster 2022, partial](https://pmc.ncbi.nlm.nih.gov/articles/PMC9588478)).
  Our setting (censored regression from 3 to 30 Hz, without 7 to 14 Hz) was chosen blind to the ratings.
- **The "excitation/inhibition balance" reading remains contested**:
  - [Gao 2017, partial](https://inc.ucsd.edu/publications/Gao-NeuroImage2017.pdf) restricts it to 30–70 Hz;
  - [Salvatore 2024, abstract](https://doi.org/10.1152/jn.00445.2023) and
    [Chakravarty 2025, partial](https://pmc.ncbi.nlm.nih.gov/articles/PMC12795805/) contradict it;
  - the link "arousal, hence flatter spectrum" holds mostly between extreme states: propofol, at 30–45 Hz
    ([Lendner 2020, partial](https://pmc.ncbi.nlm.nih.gov/articles/PMC7394547/)).

### 2.2 The exponent and emotion

| Study | Reading | N | Stimulus | Result (convention χ > 0) |
|---|---|---|---|---|
| [Borah et al. 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12319808/) | Text, largely | 28 | DEAP, 60 s clips, rating 1 to 9 | **Steeper** with arousal: β = +0.016 per point, p = 0.049; central β = +0.035, p < 0.001; no effect of valence |
| [Deodato et al. 2025](https://pubmed.ncbi.nlm.nih.gov/40665720/) | Abstract | 36 | Rest after a fear or neutral clip | **Flatter** after fear |
| [Park et al. 2026](https://www.medrxiv.org/content/10.64898/2026.06.02.26354146v1.full) | Preprint, partial | 31, intracranial | Clips of 20 to 50 s | **Flatter** depending on region; not significant at the scalp. Note: its χ is signed negatively |
| [Fan et al. 2026](https://academic.oup.com/cercor/article/36/1/bhaf335/8415985) | Partial | 120 | Images, 0–1 s | Negative images: **steeper** spectrum, d = 0.01 |
| [Kałamała et al. 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC12235562/) | Partial | 43 | Images | **Steeper** at 0–500 ms, **flatter** at 1,000–1,500 ms |
| [Waschke et al. 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC8585481) | Abstract | | Attention directed to one modality | Attention **flattens** the spectrum |

**Reading.** Vigilance, attention and the state following fear flatten the spectrum. Arousal rated during
a video (Borah) steepens it. Borah proposes a thalamic mechanism, from a simulation and not tested
directly. Three more cautious explanations remain open:

- the fitting band differs from one study to another;
- the response evoked by the stimulus rotates the spectrum at low frequencies;
- muscle flattens the spectrum above 30 Hz.

## 3. The heart: what is measurable over 10 s

| Measure | Minimum published duration | Over 10 s? |
|---|---|---|
| Heart rate | 10 s ([Shaffer 2017, partial](https://www.frontiersin.org/articles/10.3389/fpubh.2017.00258/full)) | Yes |
| RMSSD | 30 to 60 s; at 10 s, r = 0.85 with the long measure ([Munoz 2015, text](https://pmc.ncbi.nlm.nih.gov/articles/PMC4586373)) | With caveats |
| DFA alpha1 | 120 s to 1,500 beats ([Chou 2021, text](https://pmc.ncbi.nlm.nih.gov/articles/PMC8472063)) | No |
| Spectral slope β of the RR series | Up to 24 h | No |
| Time-resolved autonomic indices | 15 s ([Candia-Rivera 2025, text](https://pmc.ncbi.nlm.nih.gov/articles/PMC11732425)) | No, unless aggregated |

- **A simulation of this work** gives a standard deviation of alpha1 of 0.52 at 14 beats, while a vagal
  blockade moves it by only 0.4 to 0.5.
- **The direction of alpha1 does not identify the mechanism**: atropine, exercise and slow breathing all
  move it ([Hautala 2003, abstract](https://europepmc.org/article/MED/12914561);
  [Penttilä 2003, abstract](https://europepmc.org/article/MED/14690492)).
- **Cardiac 1/f degrades when an autonomic branch is suppressed**
  ([Struzik 2004, text](https://arxiv.org/pdf/q-bio/0410001)), but no study links it to emotional arousal.

## 4. Brain–heart coupling

### 4.1 During emotion

| Study | Reading | N | Stimulus | Method | Result |
|---|---|---|---|---|---|
| [Candia-Rivera et al. 2022, PNAS](https://pmc.ncbi.nlm.nih.gov/articles/PMC9173754) | Partial | 32 + 27 (abstract: 62) | Video clips, rated arousal | Synthetic data generation model (SDG), 15 s windows | The heart changes first; the heart → brain flow follows arousal in DEAP, not in MAHNOB. Maximum at 15–20 s |
| [Catrambone et al. 2026, IEEE TBME](https://pubmed.ncbi.nlm.nih.gov/42636116/) | Abstract | 27 | Rest, posture, emotional video | Heart → aperiodic EEG causality | Dominant heart → aperiodic flow, strengthened under emotion; no link with ratings |
| [Catrambone et al. 2025, EMBC](https://pubmed.ncbi.nlm.nih.gov/41336326/) | Abstract | 20 | Rest | 1/f exponents of the EEG and of the cardiac period | Significant coupling; a common aperiodic source assumed |
| [Fourcade et al. 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11579222/) | Passages | 29 | Virtual reality | Heartbeat-evoked potential, HF-HRV, directional model | Expected flow not confirmed |
| [Kawashima et al. 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC10906897/) | Passages | 15 | Music, 3 min | Partial correlations | Alpha correlated with nHF and arousal (alpha not separated from 1/f) |
| [Coll et al. 2021](https://eprints.whiterose.ac.uk/169093/), meta-analysis | Abstract | 45 studies | Various | Heartbeat-evoked potential (HEP) | Medium to large effects of attention and arousal, 200 to 600 ms, fronto-central; non-standardised protocols |

The "causal" of these studies means precedence in a directed model, without intervention. Candia-Rivera's
delays (15 to 30 s) exceed a 10 s video.

### 4.2 The metrics

| Family | Measure | Direction | What it needs | On our 10 s trials? |
|---|---|---|---|---|
| **Across-trial coupling** (our `coupling.py`) | Out-of-sample R² of one organ predicted by the other, trial to trial | "predicts", not "causes" | One value per trial and per organ | Yes (done) |
| **Heartbeat-evoked potential (HEP)** | EEG response averaged after each R wave | Heart → brain | Beats (already stored) and EEG | Yes: about 10 beats per trial (done, `extraction/hep.py`, git tag `archive-2026-11-29-extraction`) |
| **SDG model** (Candia-Rivera, Catrambone) | Heart → brain (sympathetic, vagal) and brain → heart coefficients, second by second | Both | Continuous EEG power and RR intervals | Yes, aggregating per trial, with 15 s windows that overflow the video (done, `extraction/sdg.py`, git tag `archive-2026-11-29-extraction`) |
| **Granger causality** | Prediction gain from the other series' past | Both | Regular, long series | Limited (about 10 RR) |
| **Transfer entropy, partial information decomposition (PID)** | Transmitted information, non-linear | Both | Long series, sensitive to length | No; possible over the session |
| **Maximal information coefficient (MIC)** | Any dependence | None | Two series | Yes, without direction |
| **Coupling of 1/f exponents** | Covariation of EEG and cardiac exponents | None | Minutes of signal | Not per trial; yes per session or per block (done, `exponents.py`) |

Sources of this table:
- the reviews "Measures and Models of Brain-Heart Interactions" and
  ["Translational perspectives on brain-heart interplay", 2026](https://www.sciencedirect.com/science/article/pii/S0010482526000831);
- [Pernice et al. 2022](https://iris.unipa.it/retrieve/5d89010b-c136-4c2b-a2b3-5f0b5209fde0/2022_Pernice_JNeurEng_postprint.pdf),
  which compares Granger causality and PID (abstract);
- [Catrambone et al. 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC8543048/), on MIC.

## 5. The pitfalls

| Pitfall | What the literature says | What we do |
|---|---|---|
| **The heart's electrical field** in the EEG | It contributes strongly to the aperiodic slope, up to explaining part of the age effect ([Schmidt et al. 2025, eLife, text](https://elifesciences.org/articles/100605)). Another work limits it to the offset ([Tröndle and Langer 2026, preprint, abstract](https://www.ant-neuro.com/blog/publication-7/the-impact-of-non-neural-sources-on-aperiodic-eeg-activity-2614)) | Subtraction of a heartbeat template, cleaned sessions, leakage per session (H2, `counter.py`, `coupling.py`) |
| **Muscle** | Visible from 8–12 Hz at 15 % contraction ([Goncharova 2003, text](https://www.neurotechcenter.org/sites/default/files/misc/EMG%20contamination%20of%20EEG%20spectral%20and%20topographical%20characteristics.pdf)); it flattens the spectrum. No brain–heart study of emotion found controls for it | EMG as a covariate; `coupling.py` removes it on both sides |
| **Eyes** | Ocular artefacts increase the exponent; common preprocessing removes them only partly (Tröndle and Langer 2026). ICA leaves residuals in free viewing ([Dimigen 2020](https://www.biorxiv.org/content/10.1101/446955v1.full-text)) | Blinks and saccades per trial until 25 November; since then the eye data is not used outside the stimulus part (misaligned, per the organisers), so this control is gone |
| **Breathing** | The aperiodic slope is locked to the respiratory phase ([Kluger et al. 2023, Nat. Commun.](https://www.nature.com/articles/s41467-023-40250-9.pdf)), which also modulates the heart | `respiration.py` (H1 to H3) |
| **Shared content** | The video entrains the EEG and the heart of all viewers ([Madsen and Parra 2022, text](https://pmc.ncbi.nlm.nih.gov/articles/PMC9802497)) | Video fixed effect; "same video, other person" control |
| **EEG reference** | Laplacian and Cz references bias the brain–heart measure ([2021, abstract](https://zenodo.org/records/5036247/files/1-s2.0-S0165027021002041-main.pdf)) | Average reference (PREPROCESSED) |
| **Surrogates** | Circular shift and phase randomisation can give up to 100 % false positives ([Harris, preprint](https://storage.prod.researchhub.com/uploads/papers/2025/11/22/2020_44uWnQ5.11.29.402719v3.full.pdf)) | Permutations across people |
| **Series length** | Transfer entropy and cardiac 1/f need minutes | Stay at the trial level, or move to the session |

## 6. The limits of our results, as seen by the literature

- **The rating is given after the video.**
  - A rating after the fact mostly summarises the peak and the end
    ([Fredrickson and Kahneman 1993](https://bear.warrington.ufl.edu/brenner/mar7588/Papers/fredr-kahneman-jpsp1993.pdf)).
  - For arousal, the gap with a continuous rating seems small, but the only comparison found covers only
    20 people ([Warsinke and Kojić 2024, preprint](https://arxiv.org/html/2404.16487v2)).
  - Attention is a competing explanation, whose direction on the exponent is not settled.
- **Coherence between feeling and physiology is modest**, even with continuous ratings
  ([Mauss et al. 2005](https://pubmed.ncbi.nlm.nih.gov/15982083/)). A small within-person effect is
  therefore expected.
- **The classic pupil and skin effects** are between-stimulus effects, which our video fixed effect
  removes. Without the videos, the pupil cannot be corrected for luminance
  ([Pansara et al. 2025, preprint](https://arxiv.org/abs/2504.13886)).
- **A small, barely significant effect is probably overestimated** (type M and S errors,
  [Gelman and Carlin 2014](https://sites.stat.columbia.edu/gelman/research/published/PPS551642_REV2.pdf)).
  Correcting it for the exponent's low reliability gives an upper bound, not an estimate.
- **Number of tests.** Exploratory analyses must be labelled, counted and all reported
  ([Nosek et al. 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC5856500)). Correction is done per family,
  that is per hypothesis ([Rubin 2017](https://philarchive.org/archive/RUBDPV)).

## 7. Predicting rated arousal: what to expect

- **High published scores come mostly from how the data are split.** On DEAP, 87 % of 101 articles have
  at least one methodological flaw, which can inflate accuracy by up to 46 points
  ([Khan et al. 2025, preprint](https://arxiv.org/abs/2508.02417)).
- **Evaluated across people, arousal decoding is close to chance.**
  - On DEAP, four networks reach 53 to 57 %, against 59 % for the trivial answer
    ([Kukhilava et al. 2025](https://arxiv.org/html/2505.18175v1)).
  - Moreno-Alcayde et al. 2024 confirm this difficulty
    ([PMC10769959](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10769959/)).
- **The leaks to close** occur between trials of the same video, between sessions of the same person, and
  between identical videos watched by different people.
- **A well-established near-chance score is publishable.** A high score would first be a sign of leakage.

## 8. The literature that guided the multimodal model

From 12 to 24 November, each lead of the multimodal model was searched in the literature before being
tested. The full text of these searches (the former parts 10 to 17, with their sources and reading level)
is in `analysis/archive/journal/ETAT_DE_L_ART_MODELE_DETAIL.md` (in French, at the git tag `archive-2026-11-28`); the test results are in
`docs/RESULTS.md`, section 8.

| Lead | What the literature says | Result for us |
|---|---|---|
| Aligning brain and body without ratings, like CLIP | feasible; measures coupling more than it improves prediction; modest scores on people never seen | the basis of the delivered model |
| More data for the alignment | BBBD open; MPED and MAHNOB-HCI under contract; Pavlov et al. 2022 (EEG and ECG) | only our own exploration recordings help (+0.012) |
| Aligning people on the same video, learning the order of ratings, per-modality objective, modality dropout | established cross-person methods, small expected gains | no confirmed gain; rating order delivered by decision |
| Pre-trained encoders and their fine-tuning (head first, LoRA) | fine-tuning helps mostly on long, channel-rich tasks | frozen, HuBERT-ECG and Mantis make the "body" member of the delivered model; fine-tuning them does not help |
| Training recipe: inner loop, false negatives, sigmoid loss, warm-up then cosine | choose each setting without touching the test people | no gain |
| Combining models | with weak, correlated models, the simple mean beats learned weights (the "forecast combination puzzle") | the simple mean stays delivered |
| The rating itself: weighting trials far from the median, fast skin response, auxiliary targets | cheap leads, specific to a median-split target | no established gain; trial weights delivered by decision |
| JEPA: predicting one signal from the others, without negatives | wins with hundreds of thousands of examples; nothing shows it beats contrastive learning at our scale | nothing, as expected |

Two lessons hold for what follows. On people never seen, arousal predicted from ECG and skin conductance
stays between 56 and 62 % (late-2023 review, arXiv 2312.16036): a few points of gain are already a good
result. And every extra test on the same trials weakens the reading of the earlier ones: a gap of less
than one point cannot be read alone.

## 9. Where does the person's part come from? What the literature says

Targeted search on 25/11, read from abstracts and records. It supports the outlook of the README and of
the project: the person's part would be the trace of their history. **It is a hypothesis: our data
do not test it.**

**1. The theory: emotion is a learned prediction.**
- [Seth 2013, *Trends Cogn. Sci.*](https://pubmed.ncbi.nlm.nih.gov/23663284/): emotion arises from an
  inference about the causes of bodily signals, from an internal model (interoceptive inference).
- [Barrett 2017, *SCAN*](https://pmc.ncbi.nlm.nih.gov/articles/PMC5390700): the brain constructs each
  emotion by predicting from past experience (constructed emotion, active inference).
- Consequence: two people in front of the same clip predict differently, depending on their experience.
  This is the very definition of our personal part.

**2. The same stimulus, different responses depending on the person.**

| Study | What it shows | Link with us |
|---|---|---|
| [Vessel et al. 2018, *Cognition*](https://pure.mpg.de/pubman/item/item_2604469_2) | Taste is shared for faces and landscapes, individual for architecture and art | The clip's part and the person's part vary with the content |
| [Finn et al. 2018, *Nat. Commun.*](https://pmc.ncbi.nlm.nih.gov/articles/PMC5966466) | A trait (paranoia) changes the brain's response to the same story, in theory-of-mind regions | The personal deviation goes through specific networks, not a global measure |
| [Dudzik et al. 2020, ICMI](https://research.tudelft.nl/files/116908207/3382507.3418814.pdf) and [Dudzik 2020, UMAP](https://research.tudelft.nl/en/publications/investigating-the-influence-of-personal-memories-on-video-induced) | Personal memories strengthen the emotion of a video; knowing them improves its prediction | The most direct support: the person's history predicts their response to the clip |

**3. On the body side: everyone has their own way of reacting.**
- [Barrett et al. 2004, *JPSP*](https://pmc.ncbi.nlm.nih.gov/articles/1224728): people who perceive their
  heart better put more emphasis on arousal in their ratings. The very way of rating arousal thus depends
  on the person.
- Lacey (individual response stereotypy, [NAS memoir](https://nap.nationalacademies.org/read/11807/chapter/13))
  and [Hoemann et al. 2020, *Sci. Rep.*](https://pmc.ncbi.nlm.nih.gov/articles/PMC7385108): the
  physiological profile of an emotion varies from one person and one situation to another.
- Consequence for a model trained on other people: it learns what is common to all, hence the clip's part.
  Each person's own link between body and feeling averages out and disappears.

**What would need measuring** to test the hypothesis: traits (questionnaires), interoception (a heartbeat
detection task), and, for each clip, its familiarity and the memories it evokes. HABS has only age and
gender. A reminder of the limit: half of the personal part is rating noise
(`analysis/readout/ceiling.py`).

## Main references

The other sources are linked in the text, with their reading level.

- Borah, Pathak, Banerjee (2025). *Imaging Neuroscience* 3, imag_a_00451.
  [PMC12319808](https://pmc.ncbi.nlm.nih.gov/articles/PMC12319808/)
- Candia-Rivera, Catrambone, Thayer, Gentili, Valenza (2022). *PNAS* 119(21), e2119599119.
  doi:10.1073/pnas.2119599119
- Catrambone et al. (2026). *IEEE TBME*. [PubMed 42636116](https://pubmed.ncbi.nlm.nih.gov/42636116/) (abstract)
- Catrambone, Cairo, Bari, Singh, Porta, Valenza (2025). IEEE EMBC.
  [PubMed 41336326](https://pubmed.ncbi.nlm.nih.gov/41336326/) (abstract)
- Coll, Hobson, Bird, Murphy (2021). *Neurosci. Biobehav. Rev.* 122, 190-200.
  doi:10.1016/j.neubiorev.2020.12.012
- Schmidt et al. (2025). *eLife* 13, RP100605. [Article](https://elifesciences.org/articles/100605)
- Kluger et al. (2023). *Nat. Commun.* doi:10.1038/s41467-023-40250-9
- Gerster et al. (2022). *Neuroinformatics* 20(4), 991-1012.
- Struzik et al. (2004). *Phys. Rev. E* 70(5), 050901.
- Deodato, Melcher, Vuilleumier (2025). *Psychophysiology* 62(7), e70103.
- Park et al. (2026). medRxiv (preprint).
- Fourcade et al. (2024). *Psychophysiology* 61(12), e14696.
- Kawashima, Shiratori, Amano (2024). *PLoS ONE* 19(3), e0298961.
- Chen et al. (2023). FACED. *Scientific Data* 10, 740. doi:10.1038/s41597-023-02650-w; Synapse syn50614194.
- Khan et al. (2025). arXiv:2508.02417 (abstract, preprint).
- Madsen, Parra (2022). *PNAS Nexus*. [PMC9802497](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9802497/) (abstract).
- Coppola et al. (2024). HuBERT-ECG. medRxiv. doi:10.1101/2024.11.14.24317328; weights
  `Edoardo-BS/hubert-ecg-base` (CC BY-NC 4.0; model card).
- Dataset: [HABSteam/multimodal-eeg-emotion](https://huggingface.co/datasets/HABSteam/multimodal-eeg-emotion);
  [hackathon.habs.ai](https://hackathon.habs.ai/).

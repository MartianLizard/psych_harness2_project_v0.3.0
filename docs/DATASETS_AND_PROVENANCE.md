# Dataset map, roles and provenance policy

## 1. General rule

No third-party data is bundled or downloaded by this scaffold. A registry entry is not a licence grant. Before use, verify the exact paper, dataset version, access method, terms, licence, source-content rights, consent/privacy implications, allowed derivative use, and overlap. Save a copy of the licence/terms and SHA-256 manifest for every acquired version. If terms are unclear, mark `blocked_pending_review` and do not download/use.

## 2. Candidate resources

| Resource | What it measures | Project role | Key limitations / checks |
|---|---|---|---|
| CODIPAD | Cognitive distortion labels on patient discourse fragments | Primary candidate for distortion task; train/dev or external evaluation only after version/rights audit | Verify exact 2026 paper/release and license; patient discourse sensitivity; parent-question grouping; original vs synthetic provenance. |
| CBT-Bench CBT-PC / CBT-FC | Primary and fine-grained core-belief expression | Small focused core-belief benchmark | Verify CC-BY-NC-4.0 and terms; small sample; fine-grained ambiguity; likely TherapistQA source overlap. |
| TherapistQA / Therapist Q&A | Patient questions and therapist answers; source corpus for several derived tasks | Source lineage / possible supplementary corpus | Sensitive patient text; verify access and downstream rights; overlap with CBT distortion/core-belief corpora. |
| Shreevastava & Foltz cognitive distortion data | Cognitive distortion spans/labels from therapist Q&A | Historical baseline / source lineage | Do not count as independent from CODIPAD or TherapistQA if source items overlap. |
| A-RSQ | Adult rejection sensitivity questionnaire | Construct definition and possible future consenting study | Instrument, not free-text dataset; do not treat scores as labels for text without a validated design. |
| ATOMIC / ATOMIC 2020 | Event commonsense relations (intent, need, want, effect, reaction, attribute) | Auxiliary event-intent/need/effect benchmark and ontology source | Plausible commonsense, not actual private motive; verify release/version/licence and relation mapping. |
| Event2Mind | Everyday events with PersonX intent/reaction and other-person reaction | Auxiliary event intention/reaction task | Multiple plausible answers; crowdsourced inference, not verified internal state; evaluate semantically. |
| Social Chemistry 101 | Rules of thumb, norms and social judgments | Auxiliary social-norm task | Norms are culturally and contextually situated; annotator population and source domain matter. |
| SBIC / Social Bias Frames | Implied stereotypes, target groups and bias frames in posts | Auxiliary text-level stereotype/bias task | Sensitive/offensive content; annotation agreement and demographic coverage limitations; label text content, not author trait. |
| MFTC | Moral foundation categories in tweets | Auxiliary moral-foundation expression | Twitter-specific sampling and annotation context; not stable moral personality. |
| MFRC | Moral foundation categories in Reddit comments | Auxiliary moral-foundation expression | Reddit-specific domain; verify variant, version and terms; not stable moral personality. |
| SocialIQA | Multiple-choice social commonsense reasoning | Auxiliary reasoning benchmark | QA benchmark, not psychological labels; preserve official task format/splits. |
| GoEmotions | Emotion labels in Reddit comments | Emotion-expression auxiliary benchmark | Emotion label does not prove internal state; Reddit domain and class imbalance. |
| EmpatheticDialogues | Dialogue situations and empathetic responses | Context/response auxiliary resource | Response quality and emotion context differ from latent-person inference. |
| ISEAR | Self-reported emotional situations | Emotion construct reference / auxiliary data | Elicited self-report; historical sampling; verify rights and label design. |
| PATTERNREFRAME | Negative/unhelpful thoughts and positive reframes | Synthetic/elicited thought-pattern development | Generated reframes are not independent naturalistic gold; verify dataset version/rights. |
| C2D2 | Chinese cognitive distortion thoughts | Future multilingual only | Exclude from English-first release; useful later for language-transfer research. |
| Indonesian CBT dataset | Indonesian cognitive-distortion sentences | Future multilingual only | Exclude from English-first release; verify English translation provenance if considered later. |
| IYAA | Attachment-related multimodal recordings and labels | Future restricted-access research only | Non-English, small, multimodal, restricted; not initial corpus. |

## 3. Dataset roles

Use one or more explicit role tags:
- `train_candidate`: training permitted by licence/terms and source rights.
- `development`: prompt/model development allowed under terms.
- `external_test`: held-out source benchmark with no leakage into examples/prompts.
- `construct_reference`: informs label definition but not model training or text accuracy.
- `source_lineage`: used to trace overlap, not counted as independent evidence.
- `blocked_pending_review`: no use until legal/ethical/rights questions resolved.

Do not combine a dataset's official test set into training. Do not use the same examples in prompt demonstrations and test. Preserve original split and source IDs.

## 4. Overlap and leakage

CODIPAD, CBT-Bench, TherapistQA/Therapist Q&A and earlier cognitive-distortion corpora may share source material. Before declaring any external validation independent:
- compare source IDs and parent question IDs;
- normalize and hash text;
- detect near duplicates and paraphrases;
- preserve provenance edges;
- group overlapping examples into the same partition;
- if overlap cannot be ruled out, describe the benchmark as related-source validation, not independent replication.

## 5. Acquisition record required for each dataset

`dataset_id`, canonical title, authors, paper DOI/arXiv/URL, official repository URL, exact version/tag/commit, retrieval date, licence text/URL, terms-of-use URL, access approval, source population/domain, sample counts by split and label, annotation method, annotator qualifications, agreement, sensitive-content flags, source lineage, overlap checks, preprocessing steps, hash manifest, permitted project roles, reviewer sign-off.

## 6. Current status

Seven datasets were source-checked on 2026-12-26 and are used for local evaluation only; human sign-off is pending. Files are in git-ignored `data/external/`. All other entries stay unverified or blocked.

| Dataset | Labels it can test | Fit |
|---|---|---|
| GoEmotions | sad, anxious, frustrated, hopeful | Good |
| EmpatheticDialogues | the same, plus calm and belonging | Feeling was given to the writer |
| MFRC | fairness | Moral views, not personal concerns |
| Loneliness causes | belonging | Good, but small |
| Appraisal-enISEAR | uncertainty, loss of control | Weak |
| crowd-enVENT | calm, sad, anxious, frustrated, loss of control | Good for emotions, rough for control |
| Story Commonsense | safety | Rough; no licence stated, private use only |

**Still without human labels:** rejection, failure, competence, and the chosen quotes.

### Concern databases

One SQLite database per label, in git-ignored `data/external/concerns/`. For these labels prefer them over the rough mappings above.

| Label | Shows it | Does not | Origin |
|---|---|---|---|
| rejection, failure, competence | 200 each | 50 each | Invented messages, `data/synthetic/concerns/` |
| fairness | 60 | 31 | Public texts, chosen one by one |
| uncertainty | 54 | 30 | Public texts, chosen one by one |
| loss of control | 39 | 34 | Public texts, chosen one by one |
| safety | 77 | 35 | Public texts, chosen one by one |

- An AI wrote the invented texts and made all labels. No human expert checked them. Good results on them do not prove quality on real texts.
- Every sender, receiver and named story character is a keyed hash (`person_…`). The same person has the same hash in all databases. Unknown senders or receivers stay empty.
- Models see "Person A" in a text, never a hash.
- The downloaded source archives are unchanged and still hold the publishers' own worker IDs.

```bash
psychbench concerns build --identity-key KEY --identity-vault VAULT
psychbench concerns person person_…
psychbench decision-evaluate --dataset concern_rejection --split dev --model NAME --out report.json
```

Keep the key and the vault outside the repository and back up the key: without it, new texts cannot be linked to the same people.

The Unhealthy Comments Corpus (hostile, dismissive, condescending and others) is stored locally but not connected, because the ontology has no such labels. No source for defensiveness was found.

This project is for personal use. The owner therefore allowed public research datasets that state no licence (2026-12-26). Check source and privacy before each download, record a missing licence, and do not pass such data on. Open availability does not mean unrestricted reuse.

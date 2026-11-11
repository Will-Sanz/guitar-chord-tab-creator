# Balanced new-source nine-chord test — November 11, 2026

Target G/C/D/A/E/Em/Am/Dm/F with equal class and performer support. Academic,
vision-only evaluation using public teaching videos, no paid compute. Preserve
the deployed model and every earlier experiment. Source media/galleries stay local.

- Guitar Couch Lessons (`Qan-YF9vXbc`) is the new failure-analysis/adaptation source.
- Mark Fitchett / Online Guitar Lessons (`-qCZ222hZa8`) and Matthew Stuart /
  Guitar Nutrition (`E0IwtVlRDcw`) are final evaluation sources. Neither source's
  classifier outputs may be opened before the improved candidate is frozen.
- Known training instructor/source IDs contain none of these three. Check source
  URLs/IDs and image hashes against existing caches. Identity overlap with anonymous
  public training photos remains unresolved: claim new known video sources,
  not guaranteed global person independence.
- Admit one completed, sustained chord window per chord/person after visual label
  review. Exclude finger-by-finger construction, hand releases, chart-only shots,
  capo and alternate chord names. Freeze timestamps and text-free hand/neck crops
  before predictions. Manual crops model the website's user-selected hand region.
- Each window is one second, sampled at 5 Hz. Average its five probabilities for
  a held-shape decision at the existing .4 cutoff; also report every frame.
  Samples within a hold are correlated, never five independent performances.
  Final test: 18 holds, exactly two per chord from two held-out performers;
  preliminary Couch comparison: nine holds, one per chord. Never pool an adapted
  source into the final estimate. Report per-performer/per-chord counts, unknown
  errors and confusion matrices. A constant chord scores 1/9 on either balanced set.
- Inspect current deployed model and the existing frozen nine-class diagnostic
  on Couch only. Use those failures to declare one bounded adaptation recipe
  before fitting. At most four fixed GPU epochs on original training replay plus
  Couch, with source/class/capture balancing and fixed seeds; no final-source
  tuning, threshold search or repeated final tests. No paid cloud training.
- Freeze candidate hashes before scoring both frozen baselines and candidate
  on Fitchett/Stuart. Preserve failures. An improvement requires strictly higher
  balanced hold accuracy overall, no lower accuracy on either final performer,
  and no lower correct count for any chord that the deployed control recognized.
  Historical source checks must also pass before any website promotion; this
  request does not justify shipping a source-specific regression.

This is a small supported-condition pilot, not a precise population estimate,
natural progression/transition test or open-set/unknown-rejection benchmark.
Teaching labels are provisional visual/description-based annotations, not an
independent human annotation study. Publish code, hashes, predictions, failures
and checks on GitHub. Keep the midterm's dated historical report intact.

## Recipe fixed after Couch failure analysis, before fitting/final inference

Deployed control and existing nine-class diagnostic both score 3/9 on Couch.
The deployed control misses C/D/Em/Am/Dm/F, mostly with confident substitutions.
Use the existing ten-output (nine plus unknown) MobileNet diagnostic as the parent;
its architecture directly supports all classes without altering the deployed route.
Freeze feature blocks before index 14 and keep batch-normalization in evaluation
mode. Adapt blocks 14 onward at lr .00005 and the classifier at .0002 with AdamW
weight decay .001. Four fixed epochs, batch 32, seed 581, no checkpoint search.
Replay all original admitted training fields, including original F photos/labels,
plus the 45 Couch frames. Keep source/class/capture balancing, multiply the six
missed classes' weights by two, then normalize mean weight to one. Each epoch
uses one view/original: in-plane angle +/-8 degrees, field-preserving shrink
.9..1, bounded shifts, contrast .8..1.2, brightness +/-15; 25% grayscale views
reduce dependence on source colors. Preserve every sample's original label.
No Fitchett/Stuart input is used in optimization or selection. One checkpoint at
epoch four, then one final comparison. This is one bounded recipe, not evidence
that its individual ingredients cause any observed gain.

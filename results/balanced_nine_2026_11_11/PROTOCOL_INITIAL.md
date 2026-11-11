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

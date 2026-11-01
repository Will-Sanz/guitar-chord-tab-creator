# Final project requirements and product plan

Reviewed read-only on November 1, 2026 in the signed-in CIS 5810 Ed course.
This distinguishes course requirements from this group's proposed product.
No posts, comments, reactions, signups, or submissions were made.

## Verified course requirements

The [official instructions post, staff post 148](https://edstem.org/us/courses/102667/discussion/8297514)
links the three-page `cis_5810_final_project_fall_2026_final.pdf`. All three pages
were read. The handout evaluates the final solution's depth, functionality,
creativity, and the learning/design process used to improve it. Our proposal
uses Option 1: assembling existing computer-vision modules into an application.
Existing APIs and open-source code are allowed with attribution; reimplementing
a neural network from scratch is not a requirement of this option.

| Milestone | Handout date | Required evidence |
| --- | --- | --- |
| Midterm report | Friday November 20 | PDF with group details, title/summary, goals/audience, pipeline, baseline, at least three development iterations building on the proposal, timeline and member duties; TA check-in that week |
| Final Project Day | Sunday December 6 | Five-minute presentation/demo; all members attend |
| Final report and materials | Thursday December 10 | PDF with group details, title/summary, problem/audience, solution/pipeline, baseline, at least three further iterations building on the midterm, timeline/duties, future work and lessons; also demo video, code, slides if any, and supporting materials |

These are the dates in the currently linked handout. Its old proposal deadline
was superseded by staff posts; the [October 8 reminder](https://edstem.org/us/courses/102667/discussion/8371432)
sets that earlier submission to October 11. No replacement for the three future
dates above was found in the project posts reviewed as of November 1. Confirm
later announcements before submission. The explicit three-page maximum applies
to the proposal; the handout gives no final-report page limit or numerical
accuracy target.

The [October 30 staff answer on demo attendance](https://edstem.org/us/courses/102667/discussion/8443624)
specifically requires every team member to attend **in person**. A Zoom-only
presentation is therefore not the plan.

The [October 24 iteration clarification, staff post 436](https://edstem.org/us/courses/102667/discussion/8436785)
requires evaluation followed by design decisions justified by results, with
consistent comparable metrics. Merely implementing the next feature is not an
iteration. Failed or rejected variants should remain in the evidence, but their
presence alone does not guarantee they satisfy the assessed iteration count.
An invalid experiment with unreliable labels is not a performance result.

The handout also requires:

- End-to-end functionality, a clear baseline, and investigation of imported
  modules rather than treating them as unexplained black boxes.
- Careful dataset construction/testing, thoughtful design and debugging, and
  a literature search that supports method choices.
- A sensible division into two or three work streams, regular TA updates, and
  self-directed experimentation.
- Submission through Gradescope. For files too large to upload, provide
  shareable links and explain them clearly in a README.
- Attribution for external code and a brief generative-AI disclosure explaining
  how the tools were used and what was copied directly from their output.

The [staff answer allowing direction changes, post 278](https://edstem.org/us/courses/102667/discussion/8371130)
allows the project to differ from the proposal if the reason is documented in
reports/submissions. Narrowing the current benchmark to C/D/G is our data-driven
scope choice; it is not a course-imposed chord vocabulary.

## Proposed final product for this group

Produce a small, usable video-to-chord application for beginner guitarists:
one entry point to process a guitar video, a simple way to specify the fretting
region, and outputs comprising an annotated video, timestamped chord sequence,
and stored reference fingerings. Declare the supported vocabulary, recording
conditions, manual steps, and unsupported cases accurately. The evaluation
must use labeled videos from source groups excluded from training, alongside
background and constant-label controls.

C/D/G is the current development scope. Am/Em can be added when independently
labeled footage is ready and the smaller task works. Exact played notes,
solo tablature, automatic fretboard detection, and occlusion recovery remain
stretch goals. The course handout does not require those particular features
or a website; those are product/research choices. The final application still
needs useful end-to-end behavior, not only scripts that produce benchmark tables.

Package the application with clear run instructions, permitted example media
or original source links, source/label manifests, final selected settings,
comparison tables, representative success/failure cases, and a short demo.
Do not publish source media with unresolved reuse terms as part of that package.

## Work plan from the current evidence

1. **Now through the next TA check-in:** review the completed comparisons and
   tutorial-only transfer demo in `TA_CHECKIN.md`. The balanced two-instructor
   experiment improves only D; the detector-context and frozen-encoder tests
   are rejected. Independently verify labels and retain the failed alignment
   and invalid-label attempt distinctly.
   Assign one member to data/labels, one to features/models, and one to
   evaluation/integration; confirm the actual group allocation together.
2. **Before November 20:** complete and explain at least three genuine iterations
   since the proposal. Keep one factor per comparison where possible. Measure
   macro F1, each class, recording-majority accuracy, coverage, and the controls.
   Build a repeatable end-to-end demonstration and a candid midterm report.
3. **After the midterm baseline:** perform at least three further justified
   iterations. Candidates depend on observed failures: more independent sources,
   the next representation/module, unsupported-case handling, and temporal
   behavior on labeled continuous progressions. Do not pre-count unperformed
   features or reuse all pre-midterm experiments as post-midterm iterations.
4. **By project day and final submission:** freeze a final design, evaluate a
   reserved instructor/source set once, prepare the five-minute in-person demo,
   and submit the report plus working code, demo video, evidence and disclosures.

The [October 28 coding-recitation announcement](https://edstem.org/us/courses/102667/discussion/8452852)
lists recorded OpenCV and PyTorch/Hugging Face sessions, a November 5 at 7 PM
PyTorch data-loading/fine-tuning session, and upcoming dataset/UI topics. These
are learning resources, not extra required deliverables.

## Current gaps to resolve

The current benchmark is small and previously inspected, the G class still
fails, and final human label/voicing review is incomplete. A full C/D/G MB
instructor candidate is now catalogued and frozen without scoring; this remains
one additional person/course, not a broad test set. A matched-recording montage cannot
substitute for those evaluation questions. Take this evidence and the narrowed
product plan to the TA; no course post establishes that our current results
already meet the final-project standard.

AI disclosure for this work: Codex and its subagents searched/read sources,
selected and visually reviewed video intervals, wrote implementation/tests and
analysis, ran experiments, and drafted the documents directly. The group must
review the generated work and retain a precise disclosure in its submissions.

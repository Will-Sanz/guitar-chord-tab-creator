# Course concepts and outside components

The local project mirror contained Homework 2 material on image gradients, edge
orientation, non-maximum suppression, and hysteresis. Its `sources/` directory was
empty when inspected. We cannot confirm coverage of other topics from this mirror.

## Directly connected to the available class material

- `core.appearance_features`: grayscale conversion, Gaussian smoothing, Canny edge
  detection, and spatial edge-density summaries. OpenCV's Canny implements gradient
  estimation, non-maximum suppression, and two-threshold hysteresis. We use its
  implementation rather than claiming to have reimplemented Canny.
- Canny uses fixed 50/100 thresholds after resizing to 128×128. Sixteen-by-sixteen
  grid cells summarize edges. The experiment tests the incremental value of those
  features against intensity-only features with the same 3-NN classifier.
- The landmark baseline subtracts wrist position and normalizes scale. This is basic
  coordinate geometry; coverage in the available course material was not verified.

## Outside components (explicitly disclosed)

- MediaPipe's pretrained hand detector/landmark model: external learned model. Its
  poor detection coverage motivated the appearance fallback; it is not in the
  final default video classification path.
- 3-nearest-neighbor classification and causal majority voting: simple supporting
  methods, but not verified as taught in the local material. No neural chord model
  is trained, and there is no HMM or MLP in the current implementation.
- Librosa pYIN pitch tracking and STFT chroma-template matching: outside audio
  methods requested as tuning and independent validation tools. Audio is not an
  input to the visual classifier and does not create verified labels automatically.

## What remains to be tested

Occlusion robustness; new players/guitars; camera motion; exact played fingering;
end-to-end chord accuracy and chord-change latency on labeled raw videos; tuner
accuracy on recorded isolated guitar strings. Unit tests establish algorithm and
I/O behavior, not these empirical performance claims.

## Iteration using the supplied recordings

The fixed-crop Canny/intensity classifier is retrained using first strums from the
five supplied recordings. A background-region control deliberately excludes the
fretting hand. Its perfect same-recording score exposes recording-specific cues:
our within-recording result is not evidence of hand-shape learning. The report
retains this negative finding alongside the working demo. Frame-level scores have
strong temporal correlation and must not be treated as hundreds of independent trials.

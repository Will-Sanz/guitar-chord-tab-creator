# Frozen MobileNet visual feature diagnostic

{
  "written_before_image_feature_extraction": true,
  "created_utc": "2026-11-01T18:15:13.134482+00:00",
  "purpose": "One fixed frozen visual encoder comparison on exact v5 data; no held-out/reserved footage, training augmentation, geometric alignment, or sweeps.",
  "protocol_file": "data/online_pilot/protocol_v5.json",
  "protocol_sha256": "3daf85e7dfdc5cc8cdac1ac66af21995a234ffb0442d215b942758b5f6de9cd2",
  "sampling": "Same interval start-inclusive/end-exclusive 2fps; 72 train, 40 validation; tight_roi and background_roi supplied by v5. Every class of each creator shares its ROI.",
  "model": {
    "name": "MobileNetV2 ONNX Model Zoo opset 12 ImageNet pretrained, frozen",
    "license": "Apache-2.0",
    "official_docs": "https://github.com/onnx/models/blob/main/validated/vision/classification/mobilenet/README.md",
    "official_preprocess": "https://github.com/onnx/models/blob/main/validated/vision/classification/imagenet_preprocess.py",
    "weights_url": "https://huggingface.co/onnxmodelzoo/mobilenetv2-12/resolve/23a2a25eaaa6fcd61865414c8a1acf13dda66b7a/mobilenetv2-12.onnx",
    "sha256": "c0c3f76d93fa3fd6580652a45618618a220fced18babf65774ed169de0432ad5",
    "bytes": 13964571,
    "feature_layer": "GlobalAveragePool_97",
    "feature_output_tensor": "464",
    "feature_dimensions": 1280,
    "excludes": "The final Gemm_104 / output 1000 ImageNet logits are not used.",
    "preprocessing": "BGR to RGB; resize shorter side to 256 with PIL bilinear, preserving aspect; center crop224; pixels /255; ImageNet RGB mean [.485,.456,.406] and std [.229,.224,.225]; NCHW float32; output L2 normalized."
  },
  "primary_classifier": "Existing core.knn k=3 Euclidean distance on L2-normalized frozen features, train examples only.",
  "secondary_classifier": "One predeclared LinearSVC C=1.0, dual=auto, max_iter=10000, tol=1e-4, random_state=0; L2-normalized frozen features; trained using training labels only. No scaling or tuning against validation.",
  "background_control": "Apply both fixed heads separately to MobileNet background_roi features using identical protocol and preprocessing.",
  "old_controls": "Recompute all four existing online_experiment.extract/evaluate descriptors and assert exact match to saved v5 metrics/predictions.",
  "checks": [
    "Model file SHA256 pinned",
    "All scored video source hashes pinned and identical to v5",
    "No split/instructor/source overlap",
    "Same exact sample metadata ordering/counts and old control scores",
    "Preprocess 1x3x224x224 finite; feature1x1280 finite/unit norm",
    "Blank input and actual crop produce distinct features",
    "Actual model-visible image crop audit without classifier label/title cues"
  ],
  "reporting": "Accuracy, macro F1, per-class recall/F1, confusion, original-source majority, all per-frame predictions and nearest training sources. Improvement requires more than constant D accuracy35% and nonzero recall for all3 classes; one validation guitarist remains insufficient generalization evidence."
}

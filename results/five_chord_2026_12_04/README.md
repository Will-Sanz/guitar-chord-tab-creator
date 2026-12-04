# Trying five open guitar chords

We trained C, D, E, E minor and G with the guitar-trained MobileNetV2. We kept an explicit Unknown label. Four fits on a hosted Colab Tesla T4 paired a hand crop or a wider fretboard crop with standard normalization or mean subtraction for each RGB image. Each fit used the study’s affine and color augmentation, the same 323 video frames and 272 shared photos, and the same development recordings. [Colab notebook](https://colab.research.google.com/drive/1IkoLDvAqlWVu6gqHzhbcTXyWyu_4mjPS) · [Published study](https://hackmd.io/1B1YNwtLSUOeyzHfWY8yQw)

| Crop and normalization | Target holds correct | Unsupported holds called one of our five |
| --- | ---: | ---: |
| Hand, standard | 3/10 | 5/8 |
| Hand, centered | 3/10 | 6/8 |
| Fretboard, standard | 3/10 | 7/8 |
| Fretboard, centered | 4/10 | 7/8 |

We selected the centered fretboard fit at epoch 2. The saved ONNX reproduced all 18 development decisions. On new performances from three more guitarists, this fit got 18/30 and the existing website got 16/30. The model accepted five of nine unsupported holds and missed the 23/30 release target, so the public site kept the nine-chord model. [Selection](selection.json) · [Browser parity](onnx-validation.json) · [Paired confirmation](../five_confirmation_2026_12_04/release-decision.json)

The next iteration follows the error. Every A minor control was called E or E minor. We add more examples of those guitar shapes and test whether naming different unsupported chords during training improves rejection.

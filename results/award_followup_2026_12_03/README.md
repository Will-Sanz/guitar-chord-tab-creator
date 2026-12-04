# Training the final MobileNetV2 classifier

The preceding two fits selected epoch three, while the guitar-trained convolutional features were still frozen. This run kept those weights fixed and fit a new linear classifier. A hosted Google Colab Tesla T4 encoded four views of 2,582 training images. The 301 supplemental photos included 237 new images and 64 previously used images explicitly labeled for rehearsal. Chords, sources within each chord, and holds within each source received equal weight. [Source audit](source_photos.json) · [Registered method](protocol.md) · [Executed Colab notebook](https://colab.research.google.com/drive/134KP090bgo3cD4gVhF9btAXZoNKoP5lk)

| Ridge penalty | Probability scale | Correct development performances |
| ---: | ---: | ---: |
| 0.01 | 4 | 9/48 |
| 0.2 | 4 | 10/48 |
| 2 | 8 | 16/48 |

The last row advanced under the registered development selection rule. On a fresh confirmation set covering ten chords and three additional guitarists, this head and the live website both scored 12/30 (40%). When each performance was scored again on an independent machine, every candidate and website decision matched Colab. [Frozen confirmation](../award_confirmation_2026_12_03/) · [Development predictions](training.json) · [Colab execution](colab-execution.json) · [Selected head weights](head.npz)

# Ten-chord guitar training

Both runs kept MobileNetV2, started from the same guitar-trained weights and ran for 18 epochs on a Google Colab Tesla T4. Each chord, source and hold received equal sampling weight within its group. We selected a checkpoint on 21 labeled development holds before opening the 60-hold test.

| Recipe | Training change | Development holds | Selected epoch |
| --- | --- | ---: | ---: |
| Guitar warm start | Project recordings and annotated photographs | 7/21 | 3 |
| Published fretboards | Added 1,041 five-chord fretboard photos and 34 B minor photos | 6/21 | 3 |

The selected recipe recognized 15/60 on the independent test. The website recognized 18/60. The two B minor hits came with five fewer correct holds on the original nine. [Paired test](../award_test_2026_12_03/README.md) · [Epoch logs](colab-execution.json) · [Model selection](selection.json) · [Runnable notebook](https://colab.research.google.com/drive/1essIDBlS23Lwjd4UjdnH9IO8opiKE1aB) · [Private team checkpoint archive](https://drive.google.com/file/d/19MTKZA92xQfsDdSJvuJ7a1erY7nffG4q/view)

We also ran the project models on the external authors’ 218 labeled test photographs. When restricted to their five chord choices, the website scored **105/218 (48.2%)**, the warm start **81/218 (37.2%)**, and the published-photo recipe **83/218 (38.1%)**. With the full website vocabulary and its unknown cutoff, the website scored 71/218. The authors report 88.07% for their own system. Some test photographs show teachers the project used in other recordings. These are per-image results with known source overlap. [Our comparison](published_photo_comparison.json) · [Authors’ study and ablations](https://hackmd.io/1B1YNwtLSUOeyzHfWY8yQw)

# Nine guitar chords with MobileNetV2

**Demo-day decision. Keep the deployed website model.** Progressively unfreezing MobileNetV2 improved the new training reference by one chord hold on each of two seeds. The deployed model recognized more holds on both evaluation sets. [Recorded-clip demo](https://colab.research.google.com/drive/1JYsV2WlCwC1_mbaeGSAVNpDY5ZiugMau) · [Executed training notebook](https://colab.research.google.com/drive/17OUYlINu-ipzFdKPW9vPh4FjIqCKGA5z) · [Checkpoints and run history](https://drive.google.com/drive/folders/1oaKxS-qr5rQmapM6jDJJS5tqPPWI1clw)

## Three experiments after the submitted midterm

All six fits used the same ImageNet initialization, nine chord labels plus an unknown class, 224-pixel RGB input and a linear classifier on MobileNetV2. Google Colab provided the Tesla T4. We sampled by chord, player and hold so clips with many neighboring frames could not dominate an epoch. The reference used 224 holds from nine players.

| Training | Change tested | Seed | Correct holds | Macro F1 | Jared | YBPlaysMusic |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Deployed website | Existing model with F routing | — | 5/18 | .235 | 2/9 | 3/9 |
| Reference | Six epochs of fine-tuning | 581 | 3/18 | .089 | 1/9 | 2/9 |
| 10 · Training data | Add 30 reviewed holds from four players | 581 | 3/18 | .136 | 2/9 | 1/9 |
| 11 · Lighting | Apply per-crop brightness normalization to the expanded data | 581 | 3/18 | .146 | 3/9 | 0/9 |
| 12 · Schedule | Train the head, then the last feature blocks, then the full network over 24 epochs | 581 | 4/18 | .140 | 2/9 | 2/9 |
| Repeat reference | Same six-epoch recipe | 582 | 3/18 | .112 | 2/9 | 1/9 |
| Repeat schedule | Same 24-epoch recipe | 582 | 4/18 | .156 | 2/9 | 2/9 |

We selected the starting recipe for iteration 12 using validation balanced accuracy and then negative log likelihood. The first three recipes tied on accuracy. The reference won the tiebreaker, so the 24-epoch runs used the original 224 holds and standard normalization. Validation selected epochs 11 and 12 for seeds 581 and 582, respectively. [Run comparison](comparison.json) · [Training and validation curves](validation.png)

## What the scores measure

Each validation guitarist played nine chords. We averaged probabilities across sampled frames of each hold and counted that hold once. A maximum probability below 0.40 produced an unknown prediction. Both players were excluded from all six fits. Their validation scores influenced checkpoint selection, and earlier project experiments had used footage from these sources.

On the 27-hold midterm development benchmark, the selected seed-581 checkpoint recognized 7/27 and the deployed website model recognized 15/27. Reloading the selected checkpoint and running inference independently reproduced all 45 of its individual decisions across the two sets. The older 17/27 midterm result came from a separate research model. [Checkpoint verification](verification.json) · [Midterm model results](https://github.com/Will-Sanz/guitar-chord-tab-creator/blob/3a5bea50b4ae806ae2409df993981cf4aafadc06/results/nine_goal_2026_11_11/README.md)

After these six runs, reviewers froze all 54 original-vocabulary holds from three additional guitarists, then added six independently formed B minor holds for a ten-chord benchmark. Its 300 images were checked for overlap with the new training package. The full-test protocol and the six-run validation in this record use different performances. [Independent evaluation manifest and freeze](../award_test_2026_12_03/README.md)

## Recorded-clip walkthrough

The presenter notebook includes five recorded team strums. Play a clip, select a guess, and open the reveal to compare the true chord with the website and staged-training predictions. The optional text clue gives a standard fingering from lowest to highest string. The recording of G shows a correct staged-training prediction. The A minor recording shows a correct website prediction. Each clip also includes the saved predictions at five samples per second. These five clips illustrate individual decisions and do not contribute to the evaluation scores. [Open the demo in Colab](https://colab.research.google.com/drive/1JYsV2WlCwC1_mbaeGSAVNpDY5ZiugMau)

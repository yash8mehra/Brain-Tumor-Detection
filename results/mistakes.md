# Mistakes

MobileNetV2 (fine-tuned), seed 42 fold 0. Written by `python src/make_figures.py --model finetuned`.

## Missed tumor: 32 images from 8 groups

| Group | Wrong images | Images in the group | Example |
|---|---|---|---|
| 13 | 10 | 17 | yes/y919.jpg |
| 34 | 6 | 28 | yes/y186.jpg |
| 83 | 5 | 6 | yes/y1451.jpg |
| 44 | 4 | 8 | yes/y957.jpg |
| 51 | 3 | 16 | yes/y870.jpg |
| 36 | 2 | 13 | yes/y1033.jpg |
| 149 | 1 | 1 | yes/y1375.jpg |
| 162 | 1 | 1 | yes/y1389.jpg |

## False alarm: 44 images from 9 groups

| Group | Wrong images | Images in the group | Example |
|---|---|---|---|
| 268 | 16 | 34 | no/no812.jpg |
| 227 | 9 | 44 | no/no1093.jpg |
| 261 | 6 | 27 | no/no1433.jpg |
| 247 | 5 | 16 | no/no1402.jpg |
| 275 | 3 | 8 | no/no92.jpg |
| 219 | 2 | 45 | no/no206.jpg |
| 230 | 1 | 2 | no/no1000.jpg |
| 280 | 1 | 1 | no/no359.jpg |
| 297 | 1 | 1 | no/no383.jpg |

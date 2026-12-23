# Where the heat lands

Deeper CNN (GAP), seed 42 fold 0. Written by `python src/make_figures.py --model gap`.

Share of the "yes" heat in each part of the image. Every group counts once in its row. The edge is 10 pixels on each side of the head outline.
If the heat were spread out evenly, every row would match the last one.

| Images            | Groups | Number of images | Inside the head | Edge of the head | Background |
|-------------------|--------|------------------|-----------------|------------------|------------|
| Correct yes       | 35     | 202              | 51.4%           | 38.6%            | 10.0%      |
| Correct no        | 12     | 119              | 53.4%           | 39.7%            | 6.9%       |
| Missed tumor      | 11     | 81               | 54.5%           | 37.6%            | 7.9%       |
| False alarm       | 13     | 118              | 50.9%           | 39.1%            | 10.0%      |
| Size of each zone | 63     | 520              | 53.7%           | 22.0%            | 24.2%      |

Skipped 81 of 601 images (no clear head outline, no background, or a blank heat map).

# Does it look at the tumor?

Written by `python src/tumor_heat.py`.

- Model: MobileNetV2 (fine-tuned), cutoff 0.09
- Br35H has outlines for 801 images. 162 of them, from 25 scans, are in the test fold.
- It found the tumor in 159 of those 162 images. The table uses the 159 of them with a heat map that isn't blank.

|                                        | Average over images | Average over scans |
|----------------------------------------|---------------------|--------------------|
| Heat inside the tumor                  | 14.3%               | 12.7%              |
| Size of the tumor (share of the image) | 5.0%                | 4.6%               |
| Hottest spot is inside the tumor       | 28.9%               | 30.1%              |

If the heat were spread out evenly, "heat inside the tumor" would match the size of the tumor. The heat map is only 7x7 before it's stretched, so some heat always spills over the edge of a small tumor.

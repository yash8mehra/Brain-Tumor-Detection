# Outside test (figshare)

Written by `python src/external_test.py`.

- Model: MobileNetV2 (fine-tuned), cutoff 0.09 (picked on Br35H validation data)
- Dropped 40 of 233 patients (746 of 3064 slices), because at least one slice matched a Br35H image at 0.9 or higher
- Every slice has a tumor, so this can't measure false alarms
- The slices are a mix of axial, coronal and sagittal views

|                                        | Average over slices | Average over patients |
|----------------------------------------|---------------------|-----------------------|
| Tumors found at the tuned cutoff       | 92.2%               | 92.0%                 |
| Tumors found at 0.5                    | 74.5%               | 74.2%                 |
| Heat inside the tumor                  | 4.7%                | 3.9%                  |
| Size of the tumor (share of the image) | 1.6%                | 1.3%                  |
| Hottest spot is inside the tumor       | 9.1%                | 7.2%                  |
| Number of slices / patients            | 2318                | 193                   |

The heat rows only use the 2138 slices where it found the tumor and the heat map wasn't blank. If the heat were spread out evenly, "heat inside the tumor" would match the size of the tumor.

---
license: agpl-3.0
library_name: ultralytics
tags:
  - object-detection
  - yolo
  - robotics
  - first-tech-challenge
pipeline_tag: object-detection
---

# beekeeper robot detector (yolo_v3det)

Detects FTC robots in broadcast video of FIRST Tech Challenge BIOBUZZ (2026–2027) matches. It is the robot detector of [beekeeper](https://github.com/allen546/beekeeper), which tracks the four robots of each match from the event livestream.

| | |
|---|---|
| File | `yolo_v3det.pt` |
| SHA-256 | `ba192d16f2c30adaf03af21f72e1e834dee794e29b00c4f2e070e448541373da` |
| Architecture | Ultralytics YOLO11s, input 960 px |
| Classes | robot |
| Licence | AGPL-3.0 (as Ultralytics) |

## Use

With beekeeper: `uv run beekeeper weights` downloads this file and checks its SHA-256.

Direct:

```python
from ultralytics import YOLO
model = YOLO("yolo_v3det.pt")
results = model.predict("frame.jpg", imgsz=960)
```

beekeeper also uses its own box filters and field mask on top of the raw detections. Raw output alone gives more false boxes (people, field elements) than the tracker sees.

## Training data

- 234 match clips from 13 event venues: CNSHQ1 40, CAONNYQ 28, CNSHQ2 23, AUWAQ 22, USWABAM2 22, USWABON1 19, USORRCM1 16, USRINKS 16, USCALAESS3 12, USCALAESS2 11, USMIWMM1 11, USOREUN 9, USMIWMM2 5.
- 9,871 training and 1,006 validation images, from public event livestreams.
- Labels were made automatically by an earlier detector and tracker. **A person did not check them.**
- Venues held out from this training: CAONMIQ, USWABAM1, USAZGLQ1, USIAMILKM1, USMOKSSWM2.

## Limits

- One camera style: fixed broadcast cameras above the field, 720p to 1080p. Robot-camera views are out of scope.
- Robots partly hidden by people, other robots or field elements are often missed or boxed only in part. beekeeper copes with this in its tracker; the detector alone does not.
- Detection accuracy per venue is not published here. beekeeper's measurements (in its `docs/measurements/`) report tracking results on a few matches; each file states its sample.
- New venues can differ in light, camera angle and field surroundings. Test on your own footage before you rely on it.

# Data of the small reader

Tesseract uses these files to check the letters and numbers of a page. They are not in git.
Put them in `models/ocr/tessdata` and set `AI_OCR_LETTERS_DATA=models/ocr/tessdata`.

| File | Source | sha256 |
|---|---|---|
| `ara.traineddata` | npm `@tesseract.js-data/ara` 1.0.0, folder `4.0.0_best_int` | `e7d6494e2ef249ee97ad151eb01e0e6ae3aaf429256442ad6af534862a2a8c0f` |
| `eng.traineddata` | npm `@tesseract.js-data/eng` 1.0.0, folder `4.0.0_best_int` | `5dc5d8d640a212c9d6184921ba103b186f50e0fed9ee716c53e6b312b400d747` |

The Docker image gets the same files from npm when it is built and checks both sha256 values, so it needs no mount.

The files in the packages are gzipped. The sha256 is of the unpacked file.

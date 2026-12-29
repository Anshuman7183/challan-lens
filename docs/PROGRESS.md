# Progress

Last updated on 29 December 2026.

## Stage 1: Challan Lens on GitHub and running on a laptop

Done:

- Version 0.2 is in git, with an Apache-2.0 licence and a `NOTICE` for the reused models and pictures.
- `scripts/get_models.py` downloads the four big models from the `models-v1` release and checks their fingerprints. A download that breaks off is tried again, up to 3 times. `start.bat` and `start.sh` run it first.
- `start.bat` works when port 8000 is already in use, and opens the page only when the server answers.
- `start.bat` and `start.sh` use Python 3.12, 3.13 or 3.14, whichever they find first. Python 3.15 does not work yet, because onnxruntime 1.32.0 has no package for it.
- `training-scripts` take their paths from the command line.
- 62 tests: the 43 of version 0.2, 11 for the model download, 8 for the start. Three number plates in the old tests were replaced with invented ones.
- GitHub runs the tests on Windows and Ubuntu with Python 3.12 and 3.14 for every push.
- `docs/HOW-IT-WORKS.md` explains every step.
- The project was renamed to Challan Lens. The Python package `tvd` and the `TVD_` settings keep their names.
- Tried like a new user: a fresh clone in a new folder, then only `start.bat`. The first try stopped because the connection dropped during a model download, which is why broken downloads are now tried again. The second try, from zero, downloaded all four models and opened the page 90 seconds after the start. After the rename it was done again from the new address, and the page opened after 55 seconds. The Python packages were already in pip's cache, so a first install on a new computer takes longer.

Measured on a Windows 11 laptop (Intel Core Ultra 5 225H, 16 GB, Python 3.12.10):

- One photo of a scooter with a two-line plate: one "no helmet" alert, plate read correctly, 76% sure.
- 4.4 seconds for the first photo, because the models load. 1.2 to 1.7 seconds for each of the next five checks of the same photo.

Checked by a reviewer on Linux with Python 3.13, from the public code at commit b874034:

- `start.sh` works from a fresh copy, and the sample photo gives the same alert, plate and confidence as on Windows.
- `export_ocr.py` and `flush_denormals.py` produce the plate model again with the same SHA-256 as the released file. The step between them, from Paddle to ONNX, uses the separate tool paddle2onnx.
- `cache_det.py`, `helmet_train.py`, `fit_helmet.py` and `helmet_aug.py` run to the end. On clear heads the helmet check gives 92.5% precision and 79% recall in this run. The README says 93% and 80%. The runs differ slightly because the blurred copies are made in a random order.
- `bench2.py` gives 88.8% exact on 1,595 plates, the same as the README.
- `bench_ocr.py` gives 80.6% exact for the Awiros reader alone and 29.8% for the general fast-plate-ocr model, on 1,596 pictures.

The training scripts cannot run on this laptop, because Windows Smart App Control blocks a part of numpy that they need. The app does not need that part.

## Not tested

- `start.sh` from start to finish after it learned to choose between Python versions. The reviewer's run was before that change. The choice itself is tested on Ubuntu for every push.
- `start.sh` on a Mac.
- A real live camera. Only a simulated one was used.
- The wrong side rule on real video. Only drawn scenes were used.
- Real Indian road video of any kind.

## Next

- Stage 2: better plates of two-wheelers and a cleaner plate model.
- Stage 3: a free online demo that runs in the visitor's browser.
- Stage 4: real Indian road video.
- Stage 5: README and demo video.

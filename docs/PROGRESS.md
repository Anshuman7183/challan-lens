# Progress

Last updated on 30 December 2026.

## Stage 1: Challan Lens on GitHub and running on a laptop

Done:

- Version 0.2 is in git, with an Apache-2.0 licence and a `NOTICE` for the reused models and pictures.
- `scripts/get_models.py` downloads the four big models from this project's releases and checks their fingerprints. A download that breaks off is tried again, up to 3 times. `start.bat` and `start.sh` run it first.
- `start.bat` works when port 8000 is already in use, and opens the page only when the server answers.
- `start.bat` and `start.sh` use Python 3.12, 3.13 or 3.14, whichever they find first. Python 3.15 does not work yet, because onnxruntime 1.32.0 has no package for it.
- `training-scripts` take their paths from the command line.
- 62 tests: the 43 of version 0.2, 11 for the model download, 8 for the start. Three number plates in the old tests were replaced with invented ones.
- GitHub runs the tests on Windows and Ubuntu with Python 3.12 and 3.14 for every push.
- `docs/HOW-IT-WORKS.md` explains every step.
- The project was renamed to Challan Lens. The Python package `tvd` and the `TVD_` settings keep their names.
- Tried like a new user: a fresh clone in a new folder, then only `start.bat`. The first try stopped because the connection dropped during a model download, which is why broken downloads are now tried again. The second try, from zero, downloaded all four models and opened the page 90 seconds after the start. After the rename it was done again from the new address, and the page opened after 55 seconds. The Python packages were already in pip's cache, so a first install on a new computer takes longer.

Measured on a Windows 11 laptop (Intel Core Ultra 5 225H, 16 GB, Python 3.12.10):

- One photo of a scooter with a two-line plate: one "no helmet" alert, plate read correctly, 76% sure. The seconds and the memory are in the table under stage 2.

Checked by a reviewer on Linux with Python 3.13, from the public code at commit b874034:

- `start.sh` works from a fresh copy, and the sample photo gives the same alert, plate and confidence as on Windows.
- `export_ocr.py` and `flush_denormals.py` produce the plate model again with the same SHA-256 as the released file. The step between them, from Paddle to ONNX, uses the separate tool paddle2onnx.
- `cache_det.py`, `helmet_train.py`, `fit_helmet.py` and `helmet_aug.py` run to the end. On clear heads the helmet check gives 92.5% precision and 79% recall in this run. The README says 93% and 80%. The runs differ slightly because the blurred copies are made in a random order.
- `bench2.py` gives 88.8% exact on 1,595 plates, the same as the README.
- `bench_ocr.py` gives 80.6% exact for the Awiros reader alone and 29.8% for the general fast-plate-ocr model, on 1,596 pictures.

The training scripts cannot run on this laptop, because Windows Smart App Control blocks a part of numpy that they need. The app does not need that part.

## Stage 2: two-line plates and a smaller plate model

Done by the reviewer on Linux:

- Two-line plates: 84% of 142 plates exactly right, up from 70%. One-line plates stay at 94% of 152.
- The plate model shrank from 75.6 to 7.7 MB with the same output, and runs about 5 times faster.
- The whole app needed 440 MB of memory for one photo, down from 701 MB.
- `start.sh` was run from start to finish at commit 5868cb0, after it learned to choose a Python version.
- The old README number for two-line plates (70% of 53 pictures) was too kind. Many of the pictures show the same plate. Per plate it was 48%, and it is 83% now.

Done on the laptop:

- The new model is in the `models-v2` release. `scripts/get_models.py` replaced only that file.
- The old and the new model gave the same output on 60 drawn plates and 10 pictures of noise. The largest difference was 0.0002.
- 71 tests, up from 62. They pass on GitHub on Windows and Ubuntu with Python 3.12 and 3.14.
- Tried like a new user at commit 48ad20e: a fresh clone, then only `start.bat`. All four models were downloaded with the right fingerprints, and the page opened after 61 seconds. The Python packages were already in pip's cache.

### A mistake found before publishing

The reviewer's change was read and tried out before it was published. It had a mistake: the rule for OD and DD took the two characters after DD as the district. Plates with a one-digit district are allowed too, so DD3A1234 was read correctly and then changed to OD3A1234, 98% sure. All 70 tests passed, because none had a DD plate with a one-digit district.

Now the district is taken from the plate format, with one or two digits. DD3A1234 stays DD, and DD5AB1234 still becomes OD5AB1234, because DD has no district 5. A new test checks this. The reviewer reproduced the mistake and agreed with the correction. The reviewer measured the accuracy numbers above again after the correction. They did not change.

### Before and after on the laptop

The sample photo of a scooter, checked on the Windows 11 laptop from stage 1 while it ran on battery. The old and the new version took turns, four rounds each. Every round started the app again and checked the photo four times.

| | Before (5868cb0) | After |
|---|---|---|
| Plate | correct | correct |
| How sure | 76% | 89% |
| First check, with loading the models | 5.3 to 6.1 seconds | 4.4 to 4.7 seconds |
| Each of the next three checks | 2.1 to 2.5 seconds | 1.8 to 2.2 seconds |
| Highest memory after one photo | 506 MB | 414 MB |
| Highest memory after four | 676 MB | 533 MB |

The memory grows on the second photo, because onnxruntime then reserves one block for each model. With that setting switched off, the new version stayed about 100 MB lower.

## Stage 3: the online demo

Live at https://anshuman7183.github.io/challan-lens/

Done by the reviewer on Linux:

- The four models with their weights in 8 bits, 38 MB instead of 146 MB, and the three sample photos.
- Compared with the normal models: the same "no helmet" answer on 178 of 180 photos, the same "triple riding" answer on 179, the same score on the second plate set, and the same found or not found plate on 151 of 160 whole photos.
- A smaller model for road users (D-FINE nano) was tried and rejected. With the same limits it found only a quarter of the riders.

Done on the laptop:

- `shrink_weights.py` gave exactly the same four files. They are in the release `web-models-v1`.
- The photo check was written again in JavaScript, in the folder `web`. It runs in the visitor's browser. There is no server.
- 24 JavaScript tests compare every small step with the Python code. 35 mistakes were put into a copy of the code on purpose. At first 4 of them were not noticed, so test cases were added. Now all 35 are.
- 7 new Python tests make sure that the expected results are up to date. There are 78 Python tests now.
- 12 browser tests open the finished site. One of them, the comparison of the three samples with the Python app, also runs in Firefox and WebKit, the engine of Safari. That makes 14 runs. The site is published only if all of them pass.
- 120 street photos from the helmet picture set: Chrome and the Python app gave the same alerts, vehicles and riders for all 120. The largest difference in a chance was 0.002. Only 1 of these photos had a plate that could be read.
- 40 photos with invented plates: the same alert and plate for all 40, and for 36 of them the app was sure enough to fill in a number.
- A photo with 48 megapixels, stored turned: the same alert and plate as in Python, after 4.5 seconds.

### The three samples

Python and Chrome with the same web models:

| Sample | Rule | Python | Chrome |
|---|---|---|---|
| No helmet | no helmet, 99.5% | TN00CL1234, 88.4% | TN00CL1234, 88.4% |
| Weak camera | no helmet, 94.2% | left empty, 21.0% | left empty, 21.0% |
| Helmets on | no alert | plate not read | plate not read |

### The live site on the laptop

Chrome 159 on the Windows 11 laptop from stage 1, plugged in. Three rounds, each with an empty browser.

| | |
|---|---|
| Download for the page | 0.3 MB |
| Download in all, after the first check | 37.5 MB |
| First check, with the download | 6.0 to 8.6 seconds |
| Second check | 1.9 to 3.5 seconds |
| Third check, without a plate to read | 1.4 to 2.4 seconds |
| First check of a second visit, no model is downloaded | 4.9 to 5.0 seconds |
| Longest pause of the page during a check | 0.24 seconds |

### What went wrong on the way

- The first version failed in Firefox in the tests on GitHub, so it was not published. The page's security policy did not allow the worker to load its own files, or the test server had refused a connection. Both were changed together, so it is not known which one it was.
- Python's small web server refused connections when several test browsers asked at the same time: 19 of 72 pages did not load completely. The tests now use their own server, `tests/web/serve.js`, with 0 of 72. It also showed that a page that loads only in part did nothing at all. Now it says so.
- The passenger in "Helmets on" is a close case for the web models: 59% "no helmet", against 17% with the normal models. An alert needs 85%, so there is none. The page shows this head as "Not sure".

## Not tested

- The online demo on a real phone. Only a phone-sized window and WebKit on Linux were used. A phone with little memory may not manage it.
- Firefox on the laptop. Windows Smart App Control blocks the Firefox of the test tool, so Firefox runs only on GitHub.
- The online demo with a screen reader. The automatic accessibility check finds no mistakes, and everything works with the keyboard, but nobody has listened to it.
- The new plate reading on plates of two-wheelers in real traffic. The test plates are mostly on trucks and vans.
- Large "IND" text between the lines of a real two-line plate. On drawn plates it can add an N to the number.
- `start.sh` on a Mac.
- A real live camera. Only a simulated one was used.
- The wrong side rule on real video. Only drawn scenes were used.
- Real Indian road video of any kind.

## Next

- Stage 4: real Indian road video.
- Stage 5: README and demo video.

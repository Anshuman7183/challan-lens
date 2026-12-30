# Progress

Last updated on 30 December 2026.

"The reviewer" in this file is not a person. It is a second AI assistant (Claude), used apart from Claude Code. "On the laptop" means measured by Claude Code. More under [Who measured this](RESULTS.md#who-measured-this).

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

## Stage 4: real Indian roads

Done by the reviewer on Linux:

- 1,128 riders in 418 road pictures from Jodhpur and Chennai were labelled by the reviewer from the pictures: helmet, no helmet or unclear. No person checked the labels one by one. The pictures used for this showed no answers of the app.
- The old helmet check flagged 91 of 652 clear helmets by mistake on these pictures. So it was replaced with one that finds the head first. It uses the same DINOv2 model, so nothing new has to be downloaded.
- The new check flags 17 of the 652, and finds 109 of 189 bare heads (116 before). Each road was judged by a version that never saw it.
- 8 pieces of the Jodhpur video, 15 seconds each at 5 pictures a second, went through the detection and the rules. Of 124 two-wheelers judged, 18 were too unclear for the reviewer to say. The old check reported 6 of 66 with helmets by mistake, the new one none. It found 27 of 40 with a bare head, the old one 29. A two-wheeler that was lost and found again counts twice.
- 340 plates of two-wheelers were compared with the picture by the reviewer. The app showed 100 numbers. 92 were right, 8 were wrong or doubtful.
- Evening out the brightness of dark pictures was tried and rejected. It changed the results by less than the difference between two runs.
- The page and the Python app gave the same alerts on 103 photos, 35 of them from the roads. The largest difference in a chance was 0.0003.
- The red box is now drawn where the head was seen. Before, it was beside the head when a rider stretched an arm.
- The page blurs the place where the head was seen as well as the usual place.
- The web models with the new check: the same "no helmet" answer as the normal models on 178 of 180 helmet photos, as before. On the 418 road photos the alerts were the same for 394.

Done on the laptop:

- 82 Python tests, 25 JavaScript tests and 13 browser tests, up from 78, 24 and 12. One browser test also runs in Firefox and WebKit, so there are 15 runs.
- 28 mistakes were put into a copy of the new lines on purpose. The first version of the tests noticed 8 of the first 24, so cases were added. Now 25 of the 28 are noticed. The other three don't change any answer.
- Measured again on the laptop: the old check flagged 89 of the 652 helmets and found 117 of the 189 bare heads. The tables in RESULTS.md keep the reviewer's 91 and 116.
- The web models were also compared here on the 418 road photos: 394 with the same alerts, the same as the reviewer found.
- `road_pictures.py` was tried here on the pictures from Chennai. The website stops answering after about 130 requests in a minute, so the script now waits and tries again.
- The training itself can't run here, because Smart App Control blocks a part of numpy that it needs. So 17 of 652 and 109 of 189 were measured only by the reviewer.

### The three samples before and after

The app on the Windows 11 laptop from stage 1, plugged in. The old and the new version took turns, three rounds each. Every round started the app again and checked the photo four times.

| Sample | | Before (fb3fc63) | After |
|---|---|---|---|
| No helmet | alert | yes, TN00CL1234 | yes, TN00CL1234 |
| | chance of no helmet | 0.995 | 0.994 |
| | first check, with loading the models | 2.4 to 3.8 seconds | 3.2 to 4.5 seconds |
| | each of the next three checks | 0.9 to 1.8 seconds | 0.9 to 1.5 seconds |
| Weak camera | alert | yes, plate left empty | yes, plate left empty |
| | chance of no helmet | 0.947 | 0.957 |
| | first check, with loading the models | 2.4 to 3.2 seconds | 2.2 to 4.2 seconds |
| | each of the next three checks | 0.7 to 1.5 seconds | 0.8 to 1.6 seconds |
| Helmets on | alert | none | none |
| | chance of no helmet, driver and passenger | 0.170 and 0.174 | 0.140 and 0.012 |
| | first check, with loading the models | 1.7 to 2.5 seconds | 2.3 to 2.5 seconds |
| | each of the next three checks | 0.2 to 0.4 seconds | 0.3 to 0.7 seconds |

The chances are the same as the reviewer's. With the web models, the passenger in "Helmets on" is now at 0.14 instead of 0.59, so the page shows "Helmet" and no longer "Not sure".

### The live site after publishing

Checked with Chrome on the laptop, at commit 5d8b54a:

- A new private window gives the new answers for all three samples: 0.994 and TN00CL1234, 0.957 with an empty plate, and no alert with 0.073 and 0.136.
- A browser that had visited the old page came back 4 minutes later. It still had all old files, and gave the old answers. After 10 minutes it had the new check, and downloaded only the new helmet weights.

### Mistakes found before publishing

The reviewer's change was read and tried out before it was published. The reviewer repeated the first two points and got the same results.

- **Old and new files together:** a browser keeps each file of the page for up to 10 minutes. With an old code file and the new helmet weights, the chance was not a number, and the page said "All good" for a bare head. Now the weights have a new name, and the page stops with "Something went wrong" if a chance is not a number. The new name alone was not enough: with the new `worker.js` and the old `detect.js` the page still said "All good". So both files check it now. All eight mixes of the old and new `worker.js`, `detect.js` and weights were tried. None says "All good" for a bare head any more.
- **The test for the red box could not fail.** It also passed with the box in the old place. Now it goes through the whole path and checks both places.
- **`road_pictures.py` stopped partway**, see above.

## Stage 5: README and moving picture

Done on the laptop:

- `docs/demo.gif` shows the live page: 17.3 seconds, 900 x 680 pixels, 0.64 MB. It is made of screenshots from the test browser. The waiting time is cut, and the mouse pointer was drawn in.
- The README is shorter. The full tables, the test sets, the models and data and the training scripts moved to [RESULTS.md](RESULTS.md). Every number of the old README was compared with the two new files. None changed and none is missing.
- The documents and the demo page now say that the reviewer is an AI assistant and not a person, and that no person checked the 1,128 labels one by one.
- The app, the models and the code of the demo page did not change, only three sentences on the page.
- 82 Python, 25 JavaScript and 13 browser tests pass on the laptop.

## New design of the demo page

Done on the laptop:

- The page starts with a real result: the sample photo with its red boxes and the plate. After a click, the real check opens in the same place. On a phone of 360 x 740 pixels, the photo, the plate, Confirm and Reject fit on one screen.
- While it works, the page shows the running step and how many MB are loaded. One line says what the visitor should do next.
- "How it works" is five pictures. "How good is it?" is four milestones, one of them with the weak result: 27 of 40, a third is missed. Details and the full table open with a click.
- The detection files did not change. The page files grew by about 17 KB.
- 20 browser tests, up from 13. One of them also runs in Firefox and WebKit, so there are 22 runs. One old test got a new selector, because the main button starts the same sample. No test was removed.
- All eight mixes of the old and new `index.html`, `style.css` and `app.js` were tried. All gave the right answers. The new page with both old files scrolls sideways on a phone.
- `docs/demo.gif` was recorded again from the live page: 18 seconds, 902 x 615 pixels, 0.6 MB. This replaces the picture from stage 5.
- The live page was checked in a new private window, phone size and dark: the three samples and a photo without a two-wheeler. All answers were right.

Mistakes found on the way: after a check, the page had no main title for screen readers, and the label of the logo did not match its text. The accessibility test found both, and the page was corrected.

## Complete repository

Done on the laptop:

- README: badges, a line of links, two screenshots of the full app, tech stack, project structure, possible next steps and author. The results and limits did not change.
- The settings table was missing `TVD_DATA`, `TVD_MODELS` and `TVD_THREADS`. They are in it now.
- The screenshots were taken with a temporary data folder. They show only the sample photos and a drawn junction.
- `CHANGELOG.md`, with the dates from the git history.
- The start and test steps of the README were followed in a fresh clone on Windows. The page opened after 90 seconds, and all Python and JavaScript tests passed.
- Release `v1.0.0`. The app still downloads its models from the older releases.
- The app, the models and the code of the demo page did not change.

## Not tested

- The online demo on a real phone. Only a phone-sized window and WebKit on Linux were used. A phone with little memory may not manage it.
- Firefox on the laptop. Windows Smart App Control blocks the Firefox of the test tool, so Firefox runs only on GitHub.
- The online demo with a screen reader. The automatic accessibility check finds no mistakes, and everything works with the keyboard, but nobody has listened to it.
- Red light and wrong side on Indian roads. They need a video from a fixed camera.
- Video at night.
- Large "IND" text between the lines of a real two-line plate. On drawn plates it can add an N to the number.
- `start.sh` on a Mac.
- A real live camera. Only a simulated one was used.
- The wrong side rule on real video. Only drawn scenes were used.

## Next

- Nothing is planned. Ideas are in the [README](../README.md#possible-next-steps).

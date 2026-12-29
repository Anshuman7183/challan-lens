# Challan Lens

[![tests](https://github.com/Anshuman7183/challan-lens/actions/workflows/tests.yml/badge.svg)](https://github.com/Anshuman7183/challan-lens/actions/workflows/tests.yml)

**Try it in your browser: https://anshuman7183.github.io/challan-lens/**

Click a sample photo and see the alert with the number plate. There is nothing to install, and the photo never leaves your device.

[![The online demo: a rider without a helmet is marked, and the number plate is read](docs/online-demo.jpg)](https://anshuman7183.github.io/challan-lens/)

*Photo: "This Is why I love India" by Fionn Kidney, [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/). The number plate was replaced with an invented one.*

Challan is the Indian word for a traffic fine. Challan Lens watches road video, finds vehicles that break a rule, reads their Indian number plate and shows an alert to a traffic officer. The officer confirms or rejects it. It is a portfolio project and does not issue real fines. Nothing is sent to a vehicle owner by itself.

The online demo checks photos. The full app, below, also checks video and live cameras.

## Start the full app

- Windows: install Python 3.12, then double-click `start.bat`. The page opens by itself.
- Mac or Linux: install Python 3.12, run `./start.sh`, then open the address it prints.

Python 3.12, 3.13 and 3.14 work, on Windows in the 64-bit version. Python 3.15 does not work yet, because onnxruntime 1.32.0 has no package for it. If several versions are installed, the start scripts pick one that works.

The address is http://localhost:8000, or the next free port if another program uses 8000.

The first start needs internet. It installs the packages and downloads the four model files (146 MB) from this project's [releases](https://github.com/Anshuman7183/challan-lens/releases). Every file is checked against its SHA-256 fingerprint. After that the app works offline.

1. Open **Cameras**, choose a picture or video from the camera, and mark the stop line, the signal light and the traffic direction.
2. Press **Check a photo or video**, choose the file and the camera.
3. Alerts appear on the left. Check the plate, then confirm or reject.

A live camera can be started from **Cameras** with its `rtsp://` address, after the camera is saved.

## What it checks

| Violation | Photo | Video | Needs |
|---|---|---|---|
| No helmet | yes | yes | |
| More than two people on a two-wheeler | yes | yes | |
| Crossed the stop line on red | | yes | stop line and signal light marked |
| Wrong side | | yes | traffic direction marked |

In video, a rule must be broken in several frames before an alert is made.

## How it works

In short. [docs/HOW-IT-WORKS.md](docs/HOW-IT-WORKS.md) explains each step and why it was done that way.

1. **D-FINE small** finds people, two-wheelers, cars, buses and trucks.
2. People are matched to the two-wheeler they sit on. Vehicles are followed from frame to frame.
3. **DINOv2 small** and a small classifier trained for this project check each rider's head for a helmet.
4. **YOLOv9 tiny** finds the plate and **Awiros ANPR-OCR** reads it. A plate seen at an angle is levelled first. A two-line plate is cut between its lines, the empty space beside the letters is trimmed, and the lines are read next to each other. The reading must fit the Indian format and a real state code. Several looks and several frames vote on the final number.
5. If the reading is below 50% sure, the plate is left empty and the officer types it.

## How good is it

Measured on 29 December 2026. The plate numbers were measured by the project's reviewer on Linux.

| Part | Result | Test |
|---|---|---|
| One-line plates | 94% exactly right (143 of 152) | second set, every plate different |
| Two-line plates | 84% exactly right (119 of 142), up from 70% in version 0.2 | second set. See the note below |
| Two-line plates, when at least 80% sure | 95% right, covers 71% | second set |
| All plates | 89.9% exactly right | first set, 1,595 pictures of 882 plates |
| All plates, when at least 90% sure | 98.7% right, covers 69% of pictures | first set |
| Helmet, clear picture | 93% of "no helmet" calls right, finds 80% of them | 1,429 heads, tested on pictures not used in training |
| Helmet, head about 32 pixels wide | 81% right, finds 56% | same, made smaller. The app skips heads under 40 pixels |
| Triple riding, single photos | 16 of 24 right | checked by eye. The wrong ones were people standing behind the bike |
| Red light | 4 of 4 crossings found, none wrong | one 31 second video, not from India |
| Wrong side | only tested with drawn scenes | |

The two plate sets are described under [Models and data](#models-and-data). The plate model's authors trained on public pictures, so some of the test plates may have been in its training. The two-line plates in the second set are mostly on trucks and vans. Plates on two-wheelers are smaller, so expect lower numbers there and on your own cameras.

The new way to read two lines was chosen on 38 of the 142 two-line plates. On the other 104 it raised exact readings from 70% to 76%. The rule for OD and DD was added after looking at the remaining mistakes. With it, the same 104 plates reach 83%.

An earlier README said 70% for two-line plates on the first set. That number was too kind, because many of its 53 pictures show the same plate. Counting each of the 26 plates once, it was 48%, and it is 83% now.

## The online demo

The [demo page](https://anshuman7183.github.io/challan-lens/) runs the photo check in the visitor's browser, with [onnxruntime-web](https://github.com/microsoft/onnxruntime). There is no server, so it costs nothing and no photo is uploaded. It is plain HTML, CSS and JavaScript in the folder [web](web), without a framework.

- **Small models:** their weights are stored in 8 bits (release [web-models-v1](https://github.com/Anshuman7183/challan-lens/releases/tag/web-models-v1)). The first check downloads 37 MB. After that the browser keeps the files.
- **Same accuracy, checked by the reviewer:** on 180 helmet photos the small models gave the same "no helmet" answer as the normal ones for 178. On the second plate set the score is the same. On 160 whole photos, mostly with tiny plates, a plate was found or not found in the same way for 151.
- **Same answer as Python:** the photo check was written again in JavaScript. With the same small models, Chrome gave the same alerts and plates as the Python app on 120 street photos and on 40 photos with invented plates. No chance or confidence differed by more than 0.003.
- **Privacy:** the page may only talk to its own site. The browser itself enforces this, and a test checks it. Heads in a visitor's own photo are blurred on the screen until the visitor switches it off.

To run it on your own computer, with Python and Node.js: `python scripts/build_site.py`, then `node tests/web/serve.js _site 4173`, and open http://localhost:4173.

## Limits

- A turn that is allowed on red (free left) is still reported. The officer rejects it.
- Plates need to be about 100 pixels wide. A wide junction camera is often not enough, so use a second, zoomed camera for plates.
- On a 4-core computer without a graphics card, a 31 second 2568x1440 video takes about 80 seconds. A live camera is checked at about 2 frames a second.
- On a Windows laptop with an Intel Core Ultra 5 225H, running on battery, one 494x520 photo takes 1.8 to 2.2 seconds. The first one takes 4.4 to 4.7 seconds because the models load. The [before and after table](docs/PROGRESS.md#before-and-after-on-the-laptop) has all numbers.
- The app needs 414 MB of memory for one photo on that laptop, and 533 MB after four. The reviewer measured 440 MB for one photo on Linux.
- Y and V look almost the same in the letters used on Indian plates, and the reader mixes them up. So the officer should compare the number with the picture.
- The app never fills in a DD plate (Dadra, Daman and Diu) by itself. The reader mixes up DD and OD (Odisha) too often, so the officer types it.
- Large "IND" text between the lines of a two-line plate can add an N to the number. This was seen on drawn plates only.
- The live camera part was tested with a simulated camera only.
- Speeding is not checked. It needs a calibrated and certified speed device.
- The online demo checks photos only, with up to 50 megapixels. It needs a browser from mid-2023 or newer. It was not tried on a real phone yet, only in a phone-sized window.

## What real police use would need

- The owner's name comes from the government VAHAN database. Only authorised agencies can get access.
- An electronic challan needs clear pictures of the offence and plate, the date, time and place, the section of the Act, and a signed certificate for the electronic record ([ministry notification, August 2021](https://pib.gov.in/PressReleasePage.aspx?PRID=1747285)). Rules changed again in 2026, so a legal officer must check the current text.
- Pictures of people are personal data. Alerts that nobody confirms are deleted after 30 days (`TVD_KEEP_DAYS`).

## Settings (environment variables)

| Name | Use |
|---|---|
| `TVD_USERS` | `ravi:password1,asha:password2`. Needed before other computers can open the app |
| `TVD_HOST` | `0.0.0.0` lets other computers open it. Put it behind HTTPS |
| `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` | Sends each alert with a picture to a Telegram chat. Telegram stores what it receives, so get approval first |
| `ALERT_WEBHOOK_URL` | Sends each alert as JSON to another system |
| `TVD_KEEP_DAYS` | Days to keep unconfirmed alerts, 30 if not set |
| `PORT` | Use exactly this port |

## History

Every decision is stored with the officer's name. Each line contains a fingerprint of the line before it, and each picture has its own fingerprint, so later changes can be noticed. `/api/health` checks the history.

## Tests

- **Python:** `pip install -r requirements.txt -r requirements-dev.txt` and then `python -m pytest tests`.
- **JavaScript:** `node --test "tests/web/*.test.js"`. The expected results come from the Python code, for drawn pictures and random numbers.
- **The finished website:** Playwright opens it in Chromium, Firefox and WebKit (the engine of Safari) and compares it with the Python app. [site.yml](.github/workflows/site.yml) has the commands. The site is published only if every test passes.

GitHub runs all of them for every push, the Python tests on Windows and Ubuntu with Python 3.12 and 3.14.

## Models and data

D-FINE (Apache-2.0), DINOv2 (Apache-2.0), open-image-models plate detector (MIT), Awiros ANPR-OCR (Apache-2.0, converted to ONNX, denormal weights set to zero, unused weights removed). Helmet classifier trained on the Bike Helmet Detection pictures by cute-face on Hugging Face (CC BY 4.0). Plate test pictures, first set: zenitsu09/indian-number-plate on Hugging Face, no licence stated, used for testing only and not included here. Second set: PawanKrGunjan/license_plates on Hugging Face (MIT), 294 different plates, not included here. In that set 65 two-line pictures were stretched too wide, so they were given a normal shape back (1.8 to 1) before the test. At least two of its labels do not match the picture and count as mistakes of the reader.

## Training scripts

`training-scripts` holds the scripts used to train and test the models. A reviewer ran them on Linux with Python 3.13, from the public code at commit b874034:

- **Plate model:** `export_ocr.py` and `flush_denormals.py` produce the plate model again, with the same SHA-256 as the released file. The step between them, from Paddle to ONNX, uses the separate tool [paddle2onnx](https://github.com/PaddlePaddle/Paddle2ONNX). No script here covers that step.
- **Helmet classifier:** `cache_det.py`, `helmet_train.py`, `fit_helmet.py` and `helmet_aug.py` run to the end. On clear heads the helmet check gives 92.5% precision and 79% recall in this run. The table above says 93% and 80%. The runs differ slightly because the blurred copies are made in a random order.
- **Plate reader test:** `bench2.py` gave 88.8% exact on 1,595 plates, the same as the README said then. The reader is better now, see the table above.
- **Plate reader comparison:** `bench_ocr.py` gives 80.6% exact for the Awiros reader alone and 29.8% for the general fast-plate-ocr model, on 1,596 pictures.

Added in stage 2, and run by the same reviewer:

- **Smaller plate model:** `prune_dead.py` removes the 90% of the weights that can never change the output. They died during the authors' training. The file shrinks from 75.6 to 7.7 MB and runs about 5 times faster. On 300 plates no output changed by more than 0.00003.
- **Both plate shapes:** `bench_shapes.py` measures one-line and two-line plates separately on a folder of pictures.

Added in stage 3:

- **Web models:** `shrink_weights.py` stores the weights of a model in 8 bits. On the laptop it gave exactly the four files that the reviewer had made on Linux.

On the author's Windows laptop, Smart App Control blocks a part of numpy that most of these scripts need. The app does not need that part. `bench_shapes.py` does run there, but it was only tried on three drawn plates.

## Licence

Apache-2.0, see [LICENSE](LICENSE). The reused models and pictures are listed with their own licences in [NOTICE](NOTICE). What is done and not tested is in [docs/PROGRESS.md](docs/PROGRESS.md).

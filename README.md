# Challan Lens

[![tests](https://github.com/Anshuman7183/challan-lens/actions/workflows/tests.yml/badge.svg)](https://github.com/Anshuman7183/challan-lens/actions/workflows/tests.yml)

Challan is the Indian word for a traffic fine. Challan Lens watches road video, finds vehicles that break a rule and reads their number plate. A person confirms every alert. It is a portfolio project and does not issue real fines.

A portfolio project on a traffic police theme. It watches road video, finds vehicles that break a rule, reads their Indian number plate and shows an alert to a traffic officer. The officer confirms or rejects it. Nothing is sent to a vehicle owner by itself.

## Start

- Windows: install Python 3.12, then double-click `start.bat`. The page opens by itself.
- Mac or Linux: install Python 3.12, run `./start.sh`, then open the address it prints.

Python 3.12, 3.13 and 3.14 work, on Windows in the 64-bit version. Python 3.15 does not work yet, because onnxruntime 1.32.0 has no package for it. If several versions are installed, the start scripts pick one that works.

The address is http://localhost:8000, or the next free port if another program uses 8000.

The first start needs internet. It installs the packages and downloads the four model files (213 MB) from the [models-v1 release](https://github.com/Anshuman7183/challan-lens/releases/tag/models-v1). Every file is checked against its SHA-256 fingerprint. After that the app works offline.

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
4. **YOLOv9 tiny** finds the plate and **Awiros ANPR-OCR** reads it. A sloped plate is straightened first, and a two-line plate is cut into its lines, which are read next to each other. The reading must fit the Indian format and a real state code. Several looks and several frames vote on the final number.
5. If the reading is below 50% sure, the plate is left empty and the officer types it.

## How good is it

Measured on 29 December 2026.

| Part | Result | Test |
|---|---|---|
| Plate reader | 88.8% of plates exactly right | 1,595 pictures of 882 Indian plates |
| Plate reader, when at least 90% sure | 98.5% right, covers 67% of pictures | same |
| Two-line plates (most two-wheelers) | 70% exactly right (47% before the lines were separated) | 53 pictures of 26 plates from the same set, so a small test. The method was chosen on these pictures too |
| One-line plates seen at an angle | 83% exactly right (70% before straightening) | 145 pictures from the same set |
| Helmet, clear picture | 93% of "no helmet" calls right, finds 80% of them | 1,429 heads, tested on pictures not used in training |
| Helmet, head about 32 pixels wide | 81% right, finds 56% | same, made smaller. The app skips heads under 40 pixels |
| Triple riding, single photos | 16 of 24 right | checked by eye. The wrong ones were people standing behind the bike |
| Red light | 4 of 4 crossings found, none wrong | one 31 second video, not from India |
| Wrong side | only tested with drawn scenes | |

The plate model's authors trained on public pictures, so some of the test plates may have been in its training. Expect lower numbers on your own cameras. Measure again there before relying on it.

## Limits

- A turn that is allowed on red (free left) is still reported. The officer rejects it.
- Plates need to be about 100 pixels wide. A wide junction camera is often not enough, so use a second, zoomed camera for plates.
- On a 4-core computer without a graphics card, a 31 second 2568x1440 video takes about 80 seconds. A live camera is checked at about 2 frames a second.
- On a Windows laptop with an Intel Core Ultra 5 225H, one 494x520 photo takes 1.2 to 1.7 seconds. The first one takes 4.4 seconds because the models load.
- The live camera part was tested with a simulated camera only.
- Speeding is not checked. It needs a calibrated and certified speed device.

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

`pip install -r requirements.txt -r requirements-dev.txt` and then `python -m pytest tests`. GitHub runs them on Windows and Ubuntu, with Python 3.12 and 3.14, for every push.

## Models and data

D-FINE (Apache-2.0), DINOv2 (Apache-2.0), open-image-models plate detector (MIT), Awiros ANPR-OCR (Apache-2.0, converted to ONNX, denormal weights set to zero). Helmet classifier trained on the Bike Helmet Detection pictures by cute-face on Hugging Face (CC BY 4.0). Plate test pictures: zenitsu09/indian-number-plate on Hugging Face, no licence stated, used for testing only and not included here.

## Training scripts

`training-scripts` holds the scripts used to train and test the models. A reviewer ran them on Linux with Python 3.13, from the public code at commit b874034:

- **Plate model:** `export_ocr.py` and `flush_denormals.py` produce the plate model again, with the same SHA-256 as the released file. The step between them, from Paddle to ONNX, uses the separate tool [paddle2onnx](https://github.com/PaddlePaddle/Paddle2ONNX). No script here covers that step.
- **Helmet classifier:** `cache_det.py`, `helmet_train.py`, `fit_helmet.py` and `helmet_aug.py` run to the end. On clear heads the helmet check gives 92.5% precision and 79% recall in this run. The table above says 93% and 80%. The runs differ slightly because the blurred copies are made in a random order.
- **Plate reader test:** `bench2.py` gives 88.8% exact on 1,595 plates, the same as the table above.
- **Plate reader comparison:** `bench_ocr.py` gives 80.6% exact for the Awiros reader alone and 29.8% for the general fast-plate-ocr model, on 1,596 pictures.

They cannot run on the author's Windows laptop, because Smart App Control blocks a part of numpy that they need. The app does not need that part.

## Licence

Apache-2.0, see [LICENSE](LICENSE). The reused models and pictures are listed with their own licences in [NOTICE](NOTICE). What is done and not tested is in [docs/PROGRESS.md](docs/PROGRESS.md).

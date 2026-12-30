# Challan Lens

Challan Lens finds riders without a helmet, reads their Indian number plate, and lets a person confirm every alert.

[![tests](https://github.com/Anshuman7183/challan-lens/actions/workflows/tests.yml/badge.svg)](https://github.com/Anshuman7183/challan-lens/actions/workflows/tests.yml)
[![website](https://github.com/Anshuman7183/challan-lens/actions/workflows/site.yml/badge.svg)](https://github.com/Anshuman7183/challan-lens/actions/workflows/site.yml)
[![live demo](https://img.shields.io/badge/live_demo-open-ffcb1f)](https://anshuman7183.github.io/challan-lens/)
[![Python 3.12 to 3.14](https://img.shields.io/badge/Python-3.12_to_3.14-0b3c9c)](#start-the-full-app)
[![licence Apache-2.0](https://img.shields.io/badge/licence-Apache--2.0-00693e)](LICENSE)

**[Live demo](https://anshuman7183.github.io/challan-lens/)** | [Results](#results) | [How it works](#how-it-works) | [Releases](https://github.com/Anshuman7183/challan-lens/releases)

[![The online demo: a click on the main button, an alert with the number plate, a click on Confirm, then a photo with helmets and no alert](docs/demo.gif)](https://anshuman7183.github.io/challan-lens/)

*The live page, waiting time cut. The first check also downloads 37 MB. Photos: "This Is why I love India" by Fionn Kidney, number plate replaced with an invented one, and "Indonesian Uber on motorcycles" by Jason Graham, cropped, number plates made unreadable. Both [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/), details in [NOTICE](NOTICE).*

## What it does

- **In a photo:** finds riders without a helmet, and more than two people on a two-wheeler.
- **In a video or live camera:** also finds crossing the stop line on red and driving on the wrong side, after a person has marked the lines once.
- **Reads the number plate**, with one or two lines. If it is less than 50% sure, it leaves the plate empty.
- **Asks an officer** to confirm or reject every alert. It is a portfolio project and does not issue real fines. "Challan" is the Indian word for a traffic fine.

<a id="how-good-is-it"></a>

## Results

| Test | Result | Tested on |
|---|---|---|
| One-line plates | 94% exactly right | 152 plates |
| Two-line plates | 84% exactly right | 142 plates, mostly on trucks and vans |
| Helmets wrongly flagged, Indian roads | 17 of 652 | 841 heads in 418 pictures |
| Bare heads found, Indian roads | 109 of 189 | the same pictures |
| Bare-headed two-wheelers in road video | 27 of 40 found, so **a third is missed** | 2 minutes of video, 40 two-wheelers with a bare head |
| Bare heads in dark pictures | 4 of 22 found, so **most are missed** | 22 bare heads from Chennai |

Most of these numbers were measured by "the reviewer". That is not a person but a second AI assistant (Claude), used apart from Claude Code. It wrote large parts of stages 2 to 4, measured most of the plate and helmet numbers, and labelled the 1,128 riders by looking at the pictures. No person checked those labels one by one.

All numbers, the test sets and the training: [docs/RESULTS.md](docs/RESULTS.md#how-good-is-it).

## Screenshots of the full app

The officer's list with an open alert. The second alert is the same photo as a weak camera would show it, so its plate stayed empty.

![The full app: a list with two alerts on the left. The open alert shows the rider and the motorcycle in red boxes, a close-up of the plate, the number TN 00 CL 1234, and buttons to confirm or reject](docs/app-alerts.jpg)

*Photo: "This Is why I love India" by Fionn Kidney, [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/), number plate replaced with an invented one.*

The setup of a camera. A person marks the stop line, the signal light and the traffic direction once.

![The Cameras screen: a drawn junction with a yellow stop line, a red box around the signal light and a green arrow for the traffic direction](docs/app-cameras.png)

*The junction is a drawing made for this picture.*

## Tech stack

| Part | Technology | Why |
|---|---|---|
| Finding and reading | D-FINE, DINOv2, YOLOv9 tiny, Awiros ANPR-OCR | open models with a free licence, fast enough without a graphics card |
| Running the models | ONNX Runtime | the same model format works in Python and in the browser |
| Pictures and video | OpenCV, NumPy | opens photos, videos and `rtsp://` cameras |
| App for the officer | FastAPI, Uvicorn, one HTML page | small, and new alerts appear by themselves |
| Alerts and history | SQLite | one file, no database server needed |
| Online demo | HTML, CSS, JavaScript, onnxruntime-web in a Web Worker | no server, no costs, and the photo stays on the device |
| Tests | pytest, Node.js test runner, Playwright, axe | code, the same answers in both languages, real browsers, accessibility |
| Publishing | GitHub Actions, GitHub Pages | free, and the page goes online only if its tests pass |

## How it works

```mermaid
flowchart TD
    A[Photo or video] --> B["Find people and vehicles<br/>(D-FINE)"]
    B --> C["Put riders on their two-wheeler<br/>(position rules)"]
    C --> D["Find the head, then check the helmet<br/>(DINOv2 + own classifiers)"]
    C --> E["Count riders. In video also:<br/>red light, wrong side"]
    D --> F{Rule broken?}
    E --> F
    F -- no --> G[No alert, plate is not read]
    F -- yes --> H["Find and read the plate<br/>(YOLOv9 + Awiros OCR + Indian format)"]
    H --> I[Officer confirms or rejects]
```

[docs/HOW-IT-WORKS.md](docs/HOW-IT-WORKS.md) explains each step and why it was done that way, on two pages.

## What I built and what I reused

This project was built with Claude Code, an AI coding tool. I chose the project, set its goals and made the final decisions. AI assistants planned the steps, wrote the code and ran the tests.

**Built for this project**

- the helmet classifier: one part finds the head, one looks for the helmet
- the rules for riders, red light and wrong side
- the search for the most likely number that is also a legal Indian one, and the reading of two-line plates
- the app for the officer, with a history in which changes can be noticed
- the online demo: the photo check written again in JavaScript, without a server

**Reused**

- D-FINE small, finds people and vehicles (Apache-2.0)
- DINOv2 small, describes the head picture (Apache-2.0)
- YOLOv9 tiny from open-image-models, finds the plate (MIT)
- Awiros ANPR-OCR, reads the plate (Apache-2.0)
- ONNX Runtime, runs the models (MIT)
- public pictures for training and testing, listed in [NOTICE](NOTICE)

## Start the full app

- **Windows:** install Python 3.12, then double-click `start.bat`. The page opens by itself.
- **Mac or Linux:** install Python 3.12, run `./start.sh`, then open the address it prints.

The first start downloads the packages and four model files (146 MB) from this project's [releases](https://github.com/Anshuman7183/challan-lens/releases), and checks each file against its SHA-256 fingerprint. After that the app works offline.

1. Open **Cameras**, choose a picture or video from the camera, and mark the stop line, the signal light and the traffic direction.
2. Press **Check a photo or video**, choose the file and the camera.
3. Alerts appear on the left. Check the plate, then confirm or reject.

<details>
<summary>Python versions, address, live camera, and what each rule needs</summary>

Python 3.12, 3.13 and 3.14 work, on Windows in the 64-bit version. Python 3.15 does not work yet, because onnxruntime 1.32.0 has no package for it. If several versions are installed, the start scripts pick one that works.

The address is http://localhost:8000, or the next free port if another program uses 8000.

A live camera can be started from **Cameras** with its `rtsp://` address, after the camera is saved.

| Violation | Photo | Video | Needs |
|---|---|---|---|
| No helmet | yes | yes | |
| More than two people on a two-wheeler | yes | yes | |
| Crossed the stop line on red | | yes | stop line and signal light marked |
| Wrong side | | yes | traffic direction marked |

In video, a rule must be broken in several frames before an alert is made.

Every decision is stored with the officer's name. Each line of this history contains a fingerprint of the line before it, and each picture has its own fingerprint, so later changes can be noticed. `/api/health` checks the history.

</details>

## Settings (environment variables)

| Name | Use |
|---|---|
| `TVD_USERS` | `ravi:password1,asha:password2`. Needed before other computers can open the app |
| `TVD_HOST` | `0.0.0.0` lets other computers open it. Put it behind HTTPS |
| `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` | Sends each alert with a picture to a Telegram chat. Telegram stores what it receives, so get approval first |
| `ALERT_WEBHOOK_URL` | Sends each alert as JSON to another system |
| `TVD_KEEP_DAYS` | Days to keep unconfirmed alerts, 30 if not set |
| `PORT` | Use exactly this port |
| `TVD_DATA`, `TVD_MODELS` | Other folders for the alerts and for the model files |
| `TVD_THREADS` | Processor threads for each model, 4 if not set |

## Tests

After the first start of the app, in the project folder:

- **Python (82 tests):** `venv\Scripts\python -m pip install -r requirements-dev.txt`, then `venv\Scripts\python -m pytest tests`. On a Mac or Linux, write `venv/bin/python`.
- **JavaScript (25 tests):** with Node.js 24, `node --test "tests/web/*.test.js"`. The expected results come from the Python code, for drawn pictures and random numbers.
- **The finished website (20 tests):** Playwright opens it in Chromium and compares it with the Python app. One test also runs in Firefox and WebKit, the engine of Safari. [site.yml](.github/workflows/site.yml) has the commands. The site is published only if every test passes.

GitHub runs all of them for every push to `main`, the Python tests on Windows and Ubuntu with Python 3.12 and 3.14.

## Project structure

```text
tvd/                 the full app (Python)
  server.py          web server and the officer's page (page.html)
  pipeline.py        from a photo or video to alerts
  detect.py          vehicles, riders, helmets, finding the plate
  plate_ocr.py       reading the plate, and the Indian number format
  rules.py           red light, wrong side, helmets, number of riders
  store.py           alerts, evidence pictures and the history
  notify.py          messages to Telegram or another system
web/                 the online demo (HTML, CSS, JavaScript) and its sample photos
models/              the helmet classifier. The four big models are downloaded into it
scripts/             download the models, build the website
training-scripts/    how the models were trained, changed and measured
tests/               Python tests. tests/web has the JavaScript and browser tests
docs/                results, explanation, progress and pictures
start.bat, start.sh  install and start the app
.github/workflows/   the tests, and publishing the website
```

## Limits

1. It misses about a third of the bare-headed two-wheelers in Indian road video, and most bare heads in dark pictures.
2. Plates need to be about 100 pixels wide. Small or blurred plates stay empty, and the officer types them.
3. The wrong side rule was only tested with drawn scenes, the red light rule on one 31 second video that is not from India, and the live camera with a simulated one.
4. Triple riding was right in only 16 of 24 photos.
5. It is not ready for the police. That needs tests on their own cameras, legal approval and access to the government owner database.

[All limits](docs/RESULTS.md#all-limits), [what real police use would need](docs/RESULTS.md#what-real-police-use-would-need), and [what was not tested](docs/PROGRESS.md#not-tested).

## Possible next steps

These are ideas, not promises:

- a test with a fixed camera on an Indian road, for red light and wrong side
- video at night
- more dark pictures for training
- a test on real phones

What changed in each stage is in the [CHANGELOG](CHANGELOG.md).

## Author

**Anshuman Nayak**: [website](https://anshuman7183.github.io), [GitHub](https://github.com/Anshuman7183)

## Credits and licence

This project's own code is under Apache-2.0, see [LICENSE](LICENSE). The reused models and pictures keep their own licences. They are all listed in [NOTICE](NOTICE), and in short under [Models and data](docs/RESULTS.md#models-and-data).

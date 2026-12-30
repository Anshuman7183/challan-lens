# Results, data and training

All numbers of Challan Lens, the bad ones too. The short version is in the [README](../README.md). [HOW-IT-WORKS.md](HOW-IT-WORKS.md) explains the steps.

- [Who measured this](#who-measured-this)
- [How good is it](#how-good-is-it)
- [The test sets](#the-test-sets)
- [Real Indian roads](#real-indian-roads)
- [The online demo](#the-online-demo)
- [Speed and memory](#speed-and-memory)
- [All limits](#all-limits)
- [What real police use would need](#what-real-police-use-would-need)
- [Models and data](#models-and-data)
- [Training scripts](#training-scripts)

## Who measured this

"The reviewer" on this page is not a person. It is a second AI assistant (Claude), used apart from Claude Code. It wrote large parts of stages 2 to 4, measured most of the plate and helmet numbers, and labelled the 1,128 riders on Indian roads by looking at the pictures. No person checked those labels one by one. So the reviewer also measured things that it had built itself. "On the laptop" means that Claude Code measured it on the author's Windows laptop.

## How good is it

Measured on 29 and 30 December 2026. The plate and helmet numbers were measured by the reviewer on Linux.

| Part | Result | Test |
|---|---|---|
| One-line plates | 94% exactly right (143 of 152) | second set, every plate different |
| Two-line plates | 84% exactly right (119 of 142), up from 70% in version 0.2 | second set. See the note below |
| Two-line plates, when at least 80% sure | 95% right, covers 71% | second set |
| All plates | 89.9% exactly right | first set, 1,595 pictures of 882 plates |
| All plates, when at least 90% sure | 98.7% right, covers 69% of pictures | first set |
| Helmet, clear picture | 95% of "no helmet" calls right, finds 78% of them | 1,429 heads, tested on pictures not used in training |
| Helmet, the same heads made 48 pixels wide | 90% right, finds 63% | the app skips heads under 40 pixels |
| Helmet, Indian roads, single pictures | 17 of 652 helmets wrongly flagged (91 before stage 4), 109 of 189 bare heads found (116 before) | Jodhpur and Chennai, labelled by the reviewer from the pictures. Each road was judged by a version that never saw it |
| Helmet, Indian road video | none of 66 two-wheelers wrongly reported (6 before), 27 of 40 with a bare head found (29 before) | 8 pieces from Jodhpur, 2 minutes in total, filmed from a moving car |
| Plates of two-wheelers on Indian roads | 92 of 100 shown numbers right. When at least 80% sure, 77 of 78 | Jodhpur, 340 plates at least 45 pixels wide. The other 240 stayed empty, many of them blurred by movement |
| Triple riding, single photos | 16 of 24 right | the reviewer compared them with the pictures, before stage 1. The wrong ones were people standing behind the bike |
| Red light | 4 of 4 crossings found, none wrong | one 31 second video, not from India |
| Wrong side | only tested with drawn scenes | |

## The test sets

The two plate sets are described under [Models and data](#models-and-data). The plate model's authors trained on public pictures, so some of the test plates may have been in its training. The two-line plates in the second set are mostly on trucks and vans. Plates on two-wheelers are smaller and often blurred, so many of them stay empty, as the Jodhpur test shows.

The new way to read two lines was chosen on 38 of the 142 two-line plates. On the other 104 it raised exact readings from 70% to 76%. The rule for OD and DD was added after looking at the remaining mistakes. With it, the same 104 plates reach 83%.

An earlier README said 70% for two-line plates on the first set. That number was too kind, because many of its 53 pictures show the same plate. Counting each of the 26 plates once, it was 48%, and it is 83% now.

## Real Indian roads

Until stage 4 the helmet check was only tested on the kind of pictures it was trained on. On real roads it was much worse, because most riders are seen from behind and the head is a small part of the crop. The new check finds the head first. It was trained on the old pictures and on 841 heads from three road recordings, labelled by the reviewer.

| "No helmet" at 85% or more | Helmets wrongly flagged, before | now | Bare heads found, before | now |
|---|---|---|---|---|
| Jodhpur, dry | 32 of 300 | 10 | 94 of 146 | 90 |
| Jodhpur, rain | 2 of 16 | 1 | 15 of 21 | 15 |
| Chennai, dark pictures | 57 of 336 | 6 | 7 of 22 | 4 |

"Now" is a version that was trained without that road. Another 287 heads were too unclear for the reviewer to judge. 46 of them were flagged, so an officer still has to look at every alert. In the dark Chennai pictures most bare heads are missed.

## The online demo

The [demo page](https://anshuman7183.github.io/challan-lens/) runs the photo check in the visitor's browser, with [onnxruntime-web](https://github.com/microsoft/onnxruntime). There is no server, so it costs nothing and no photo is uploaded. It is plain HTML, CSS and JavaScript in the folder [web](../web), without a framework.

- **Small models:** their weights are stored in 8 bits (release [web-models-v1](https://github.com/Anshuman7183/challan-lens/releases/tag/web-models-v1)). The first check downloads 37 MB. After that the browser keeps the files.
- **Same accuracy, checked by the reviewer:** on 180 helmet photos the small models gave the same "no helmet" answer as the normal ones for 178, with the old and with the new helmet check. On the 418 road photos the alerts were the same for 394, measured by the reviewer and again on the laptop. On the second plate set the score is the same. On 160 whole photos, mostly with tiny plates, a plate was found or not found in the same way for 151.
- **Same answer as Python:** the photo check was written again in JavaScript. With the same small models, Chrome gave the same alerts and plates as the Python app on 120 street photos and on 40 photos with invented plates, and no chance or confidence differed by more than 0.003. That was before stage 4. With the new helmet check the reviewer compared 103 photos: the same alerts, and no chance differed by more than 0.0003.
- **Privacy:** the page may only talk to its own site. The browser itself enforces this, and a test checks it. Heads in a visitor's own photo are blurred on the screen until the visitor switches it off.

To run it on your own computer, with Python and Node.js: `python scripts/build_site.py`, then `node tests/web/serve.js _site 4173`, and open http://localhost:4173.

## Speed and memory

- On a 4-core computer without a graphics card, a 31 second 2568x1440 video takes about 80 seconds. A live camera is checked at about 2 frames a second.
- On a Windows laptop with an Intel Core Ultra 5 225H, plugged in, a photo with an alert takes 0.8 to 1.6 seconds. The first one takes 2.2 to 4.5 seconds because the models load. On battery it was slower: another photo took 1.8 to 2.2 and 4.4 to 4.7 seconds, before stage 4. All times are in [PROGRESS.md](PROGRESS.md#the-three-samples-before-and-after).
- The app needs 414 MB of memory for one photo on that laptop, and 533 MB after four. The reviewer measured 440 MB for one photo on Linux.

## All limits

- A turn that is allowed on red (free left) is still reported. The officer rejects it.
- Plates need to be about 100 pixels wide. A wide junction camera is often not enough, so use a second, zoomed camera for plates.
- Y and V look almost the same in the letters used on Indian plates, and the reader mixes them up. So the officer should compare the number with the picture.
- The app never fills in a DD plate (Dadra, Daman and Diu) by itself. The reader mixes up DD and OD (Odisha) too often, so the officer types it.
- Large "IND" text between the lines of a two-line plate can add an N to the number. This was seen on drawn plates only.
- The live camera part was tested with a simulated camera only.
- In the road video, two two-wheelers carried three people. The app reported neither of them.
- Red light and wrong side need a fixed camera, so they could not be tested with the video from the car.
- Speeding is not checked. It needs a calibrated and certified speed device.
- The online demo checks photos only, with up to 50 megapixels. It needs a browser from mid-2023 or newer. It was not tried on a real phone yet, only in a phone-sized window.

What was never tested is listed in [PROGRESS.md](PROGRESS.md#not-tested).

## What real police use would need

- The owner's name comes from the government VAHAN database. Only authorised agencies can get access.
- An electronic challan needs clear pictures of the offence and plate, the date, time and place, the section of the Act, and a signed certificate for the electronic record ([ministry notification, August 2021](https://pib.gov.in/PressReleasePage.aspx?PRID=1747285)). Rules changed again in 2026, so a legal officer must check the current text.
- Pictures of people are personal data. Alerts that nobody confirms are deleted after 30 days (`TVD_KEEP_DAYS`).

## Models and data

The full licence notes are in [NOTICE](../NOTICE).

**Models**

| Model | Use | Licence |
|---|---|---|
| D-FINE small | finds people and vehicles | Apache-2.0 |
| DINOv2 small | describes the head picture | Apache-2.0 |
| open-image-models plate detector (YOLOv9 tiny) | finds the plate | MIT |
| Awiros ANPR-OCR | reads the plate | Apache-2.0. Converted to ONNX, denormal weights set to zero, unused weights removed |

**Pictures for the helmet classifier:** the Bike Helmet Detection pictures by cute-face on Hugging Face (CC BY 4.0), and road pictures from [IDS-JODHA](https://doi.org/10.5281/zenodo.17258045) and the [Chennai Traffic Dataset](https://doi.org/10.5281/zenodo.21545806) (both CC BY 4.0). Only the positions of the heads and the answers yes, no or unclear are included here, not the pictures.

**Plate test pictures, first set:** zenitsu09/indian-number-plate on Hugging Face, no licence stated, used for testing only and not included here.

**Plate test pictures, second set:** PawanKrGunjan/license_plates on Hugging Face (MIT), 294 different plates, not included here. In that set 65 two-line pictures were stretched too wide, so they were given a normal shape back (1.8 to 1) before the test. At least two of its labels do not match the picture and count as mistakes of the reader.

## Training scripts

`training-scripts` holds the scripts used to train and test the models. The reviewer ran them on Linux with Python 3.13, from the public code at commit b874034:

- **Plate model:** `export_ocr.py` and `flush_denormals.py` produce the plate model again, with the same SHA-256 as the released file. The step between them, from Paddle to ONNX, uses the separate tool [paddle2onnx](https://github.com/PaddlePaddle/Paddle2ONNX). No script here covers that step.
- **Plate reader test:** `bench2.py` gave 88.8% exact on 1,595 plates, the same as the README said then. The reader is better now, see the table above.
- **Plate reader comparison:** `bench_ocr.py` gives 80.6% exact for the Awiros reader alone and 29.8% for the general fast-plate-ocr model, on 1,596 pictures.

Added in stage 2, and run by the reviewer:

- **Smaller plate model:** `prune_dead.py` removes the 90% of the weights that can never change the output. They died during the authors' training. The file shrinks from 75.6 to 7.7 MB and runs about 5 times faster. On 300 plates no output changed by more than 0.00003.
- **Both plate shapes:** `bench_shapes.py` measures one-line and two-line plates separately on a folder of pictures.

Added in stage 3:

- **Web models:** `shrink_weights.py` stores the weights of a model in 8 bits. On the laptop it gave exactly the four files that the reviewer had made on Linux.

Added in stage 4, and run by the reviewer:

- **Helmet classifier:** `cache_det.py` finds the people in the helmet pictures. `road_pictures.py` downloads only the 418 road pictures it needs, about 440 MB out of 177 GB. `helmet_parts.py` trains the released `models/helmet.npz` and prints the numbers in the tables above. It takes about 2 minutes. The three older helmet scripts were removed.

On the author's Windows laptop, Smart App Control blocks a part of numpy that most of these scripts need. The app does not need that part. `bench_shapes.py` does run there, but it was only tried on three drawn plates.

# Progress

Last updated on 29 December 2026.

## Stage 1: GitHub and running on a laptop

Done:

- Version 0.2 is in git, with an Apache-2.0 licence and a `NOTICE` for the reused models and pictures.
- `scripts/get_models.py` downloads the four big models from the `models-v1` release and checks their fingerprints. A download that breaks off is tried again, up to 3 times. `start.bat` and `start.sh` run it first.
- `start.bat` works when port 8000 is already in use, and opens the page only when the server answers.
- `training-scripts` take their paths from the command line.
- 56 tests: the 43 of version 0.2, 11 for the model download, 2 for the start. Three number plates in the old tests were replaced with invented ones.
- GitHub runs the tests on Windows and Ubuntu with Python 3.12 for every push.
- `docs/HOW-IT-WORKS.md` explains every step.
- Tried like a new user: a fresh clone in a new folder, then only `start.bat`. The first try stopped because the connection dropped during a model download, which is why broken downloads are now tried again. The second try, from zero, downloaded all four models and opened the page 90 seconds after the start. The Python packages were already in pip's cache, so a first install on a new computer takes longer.

Measured on a Windows 11 laptop (Intel Core Ultra 5 225H, 16 GB, Python 3.12.10):

- One photo of a scooter with a two-line plate: one "no helmet" alert, plate read correctly, 76% sure.
- 4.4 seconds for the first photo, because the models load. 1.2 to 1.7 seconds for each of the next five checks of the same photo.

## Not tested

- The training scripts after the path change. Only their syntax and help pages were checked. Windows Smart App Control blocks a part of numpy that they need on this laptop. The app does not need that part.
- `start.sh` on a real Mac or Linux computer.
- A real live camera. Only a simulated one was used.
- The wrong side rule on real video. Only drawn scenes were used.
- Real Indian road video of any kind.

## Next

- Stage 2: better plates of two-wheelers and a cleaner plate model.
- Stage 3: a free online demo that runs in the visitor's browser.
- Stage 4: real Indian road video.
- Stage 5: README and demo video.

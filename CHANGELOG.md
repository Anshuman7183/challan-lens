# Changelog

One section for each stage of the work. Dates and commits are from the git history. Details are in [docs/PROGRESS.md](docs/PROGRESS.md).

## 1.0.0: complete repository, 30 December 2026

- README with screenshots of the full app, tech stack, project structure and next steps
- This changelog, and the first release of the whole project

## New design of the demo page, 30 December 2026

Commits `b7a7429` to `3036c4c`

- The page starts with a real result, and the check opens in the same place
- Five pictures explain the steps, and four milestones show the results, one of them weak
- 20 browser tests, up from 13

## Stage 5: README and moving picture, 30 December 2026

Commits `7a28270` to `4e1cf75`

- Shorter README with a moving picture. The details moved to `docs/RESULTS.md`
- The documents say plainly that the reviewer is an AI assistant

## Stage 4: real Indian roads, 30 December 2026

Commits `835a937` to `d6bf3ee`

- New helmet check that finds the head first. It wrongly flags 17 of 652 helmets on Indian roads, before it was 91
- Training scripts and the table of labelled riders
- The page stops with a message if old and new files do not fit together

## Stage 3: the online demo, 30 December 2026

Commits `86af5c0` to `14db07f`

- The photo check in JavaScript, in the visitor's browser and without a server
- Small web models, 38 MB instead of 146 MB (release `web-models-v1`)
- Browser tests, and publishing on GitHub Pages

## Stage 2: two-line plates and a smaller plate model, 29 December 2026

Commits `7fc7e94` to `3fc7bc2`

- Two-line plates: 84% of 142 read exactly right, up from 70%
- Plate model of 7.7 MB instead of 75.6 MB, with the same output (release `models-v2`)
- A DD plate is always typed by the officer

## Stage 1: on GitHub and running on a laptop, 29 December 2026

Commits `203ffac` to `89f443e`

- Version 0.2 in git, with licence and credits
- The start scripts download the models and check them (release `models-v1`), and pick a working Python and a free port
- Tests on Windows and Ubuntu for every push
- The project was renamed to Challan Lens

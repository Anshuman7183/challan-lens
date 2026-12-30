# How it works

A picture, or about 6 frames per second of a video, goes through these steps. All numbers: [RESULTS.md](RESULTS.md).

## 1. Finding vehicles and people

- **In:** the picture. **Out:** a box, a type and a score for each person, two-wheeler, car, bus and truck.
- **Done by:** D-FINE small, a ready-made model.
- **Why:** it knows these road users, has a free licence and runs without a graphics card.

## 2. Deciding who sits on which two-wheeler

- **In:** the boxes. **Out:** a list of riders for each two-wheeler.
- **Done by:** position rules. A rider overlaps the bike sideways, has the head above it and the feet at its level, and is about the right size. A person found twice, or standing far behind, is dropped.
- **Why:** rules need no training pictures, and I can explain every decision.

## 3. Following a vehicle from frame to frame

- **In:** the boxes of each new frame. **Out:** one track per vehicle, with its path.
- **Done by:** a small tracker guesses from the speed where a vehicle should be and takes the best box.
- **Why:** one bad frame must not make an alert. Helmet and triple riding need at least 4 frames.

## 4. The helmet check

- **In:** the top part of each rider's box. **Out:** the chance of no helmet, and where the head is.
- **Done by:** DINOv2 small describes 9 x 9 small parts of this picture, each with 384 numbers. A first small classifier says which parts show the head. A second one looks only at those parts and decides: helmet or no helmet.
- **Why two steps:** from behind, the head is only a small part of the picture. The first version mixed it with shoulders and road. On Indian roads it flagged 91 of 652 helmets by mistake, now 17.
- **Why heads under 40 pixels are skipped:** on clear heads, 95% of "no helmet" calls are right. At 48 pixels it is 90%, and more bare heads are missed. No answer is better than a wrong accusation.

## 5. The red light rule and the wrong side rule

- **In:** the tracks, plus the stop line, signal light and traffic direction that a person drew once for the camera. **Out:** an alert, or nothing.
- **Red light:** the colour of the lit lamp is measured inside the drawn box. The point where the vehicle touches the road must cross the stop line after at least 1 second of red.
- **Wrong side:** it must move against the arrow for at least 1 second and by more than its size.
- **Why:** these are questions of place and time, so geometry is enough. The 1 second protects a driver who is caught by the change of lights.

## 6. Finding and reading the plate

- **In:** the vehicle's part of the picture. **Out:** a plate number and how sure it is, or an empty box.
- **Finding:** YOLOv9 tiny, ready-made. **Reading:** Awiros ANPR-OCR, ready-made. It gives a chance for every character at every position.
- **Indian format rule:** the code looks for the most likely text that is also a legal Indian number with a real state code. An "O" where a digit must be becomes "0", and "IND" on the frame is dropped.
- **Two-line plates:** most two-wheelers have them, but the reader expects one line. So the plate is levelled and cut at the emptiest row near the middle. If that row is not nearly empty, it is a one-line plate. The empty space beside the letters is trimmed, because the reader invents letters in gaps, and the lines are put side by side. On 142 plates exact readings rose from 70% to 84%.
- **OD or DD:** the reader often reads Odisha's code OD as DD (Dadra, Daman and Diu). DD only has the districts 01 to 03, so DD05 has to be OD05. For those three, DD needs much better evidence, and even then the officer types the plate.
- **Voting:** several versions of the plate picture, and several frames of a video, vote. If they disagree, the confidence drops. Below 50% the box stays empty and the officer types the number.

## 7. Why an officer must confirm every alert

- **In:** the alert with its pictures. **Out:** confirmed or rejected, with the officer's name.
- **Why:** the models make mistakes, and a mistake here accuses a real person. The app also can't know the exceptions, such as a free left turn on red, or a Sikh rider in a turban, who needs no helmet. Every decision goes into a history.

## 8. The online demo

- **In:** a photo. **Out:** the same alert as in the app, on a [web page](https://anshuman7183.github.io/challan-lens/).
- **Done by:** the photo steps from above, written again in JavaScript, and the same four models with their weights stored in 8 bits. Everything runs in the visitor's browser.

## Twelve interview questions

1. **What did you build and what did you reuse?** The detection and reading models are ready-made open models: D-FINE, DINOv2, YOLOv9 tiny and Awiros ANPR-OCR. Built for this project: the helmet classifier, the rules, the plate format search, the two-line plate handling and the app. I built it with Claude Code. A second AI assistant (Claude) reviewed it and wrote large parts too.
2. **Why not train one model for everything?** There were only 2,270 labelled heads, too few for a big model, and it has to run without a graphics card. Separate steps can also be tested and replaced one by one.
3. **How did you test the helmet classifier fairly?** Pictures were split into five groups, and each group was judged by a classifier that had not seen it. The harder test was riders on real roads in Jodhpur and Chennai, each road judged by a version that never saw it. The second AI assistant labelled these riders from the pictures and measured the result. No person checked each label.
4. **How good is the plate reader?** On a second set of 294 different plates, 94% of the one-line plates and 84% of the two-line plates were read exactly right. Some of them may have been in the model's training, so I expect less on a new camera.
5. **What does "89% sure" mean?** It is the chance of the weakest character, lowered when the votes disagree. It is a warning sign, not a promise.
6. **What if two vehicles pass close together?** The tracker can mix them up. It compares position, speed, size and type, but not looks.
7. **Is the evidence safe from changes?** Changes can be noticed, not prevented. Each picture has a fingerprint, and each history line includes the one before. Someone with full access to the computer could rebuild it all.
8. **What is weakest today?** On Indian road video it finds 27 of 40 two-wheelers with a bare head, so it misses a third. In dark pictures it misses most. Wrong side was tested only with drawn scenes, red light on one foreign video, and the live camera with a simulated one. Triple riding was right in 16 of 24 photos.
9. **How fast is it?** On my laptop (Intel Core Ultra 5 225H, plugged in) a photo with an alert takes 0.8 to 1.6 seconds, and the first one 2.2 to 4.5 seconds because the models load.
10. **Could the police use it tomorrow?** No. It needs tests on their own cameras, legal approval, access to the government owner database and signed certificates for the evidence.
11. **Why does it run in the browser?** It costs nothing, nobody waits for a sleeping server, and the photo stays on the visitor's device. The price is a 37 MB download the first time, and photos only.
12. **How do you know the JavaScript gives the same answer as the Python code?** The Python code writes the expected result of each small step, and the JavaScript must match it, for most pictures to the exact pixel. Before the page is published, it is compared with the Python app on the sample photos. On 103 other photos all alerts were the same.

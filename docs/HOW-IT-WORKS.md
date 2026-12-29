# How it works

A picture, or about 6 frames per second of a video, goes through these steps. The accuracy numbers come from the [README](../README.md#how-good-is-it).

## 1. Finding vehicles and people

- **In:** the picture. **Out:** a box, a type and a score for each person, two-wheeler, car, bus and truck.
- **Done by:** D-FINE small, a ready-made model.
- **Why:** it already knows these road users, has a free licence and runs without a graphics card.

## 2. Deciding who sits on which two-wheeler

- **In:** the boxes. **Out:** a list of riders for each two-wheeler.
- **Done by:** position rules. A rider overlaps the bike sideways, has the head above it and the feet at its level, and is about the right size. A person found twice, or standing far behind, is dropped.
- **Why:** rules need no training pictures, and I can explain every decision.

## 3. Following a vehicle from frame to frame

- **In:** the boxes of each new frame. **Out:** one track per vehicle, with its path.
- **Done by:** a small tracker. It guesses where each vehicle should be from its speed, then takes the box that fits best. A vehicle not seen for 1 second is forgotten.
- **Why:** one bad frame must not make an alert. Helmet and triple riding need at least 4 frames.

## 4. The helmet check

- **In:** the top part of each rider's box. **Out:** the chance that there is no helmet.
- **Done by:** DINOv2 small turns the head picture into 768 numbers. A small classifier trained for this project judges them.
- **Why:** there were only 1,429 labelled heads. That is too few to train a big model, but enough for a small classifier on top of one.
- **Why heads under 40 pixels are skipped:** on clear heads, 93% of "no helmet" calls are right. At about 32 pixels it is 81%, and almost half of the bare heads are missed. No answer is better than a wrong accusation.

## 5. The red light rule and the wrong side rule

- **In:** the tracks, plus the stop line, signal light and traffic direction that a person drew once for the camera. **Out:** an alert, or nothing.
- **Red light:** the colour of the lit lamp is measured inside the drawn box. The point where the vehicle touches the road must cross the stop line after the light has been red for at least 1 second.
- **Wrong side:** the vehicle must move against the arrow for at least 1 second, and by more than its own size.
- **Why:** these are questions of place and time, so geometry is enough. The 1 second protects a driver who is caught by the change of lights.

## 6. Finding and reading the plate

- **In:** the vehicle's part of the picture. **Out:** a plate number and how sure it is, or an empty box.
- **Finding:** YOLOv9 tiny, ready-made. **Reading:** Awiros ANPR-OCR, ready-made. It gives a chance for every character at every position.
- **Indian format rule:** the code looks for the most likely text that is also a legal Indian number with a real state code. An "O" where a digit must be becomes "0", and "IND" on the frame is dropped.
- **Two-line plates:** most two-wheelers have them, but the reader expects one line. So the plate is levelled and cut at the emptiest row near the middle. If that row is not nearly empty, it is a one-line plate. The empty space beside the letters is trimmed, because the reader fills gaps with invented letters. Then the two lines are put next to each other. On 142 plates, 84% are read exactly right this way, up from 70%.
- **OD or DD:** the reader often takes the O of Odisha's code OD for a D. DD (Dadra, Daman and Diu) only has the districts 01 to 03, so DD05 has to be OD05. For those three districts, DD needs much better evidence, because Odisha has about 25 times as many vehicles. Even then the app never fills in a DD plate by itself. The officer types it.
- **Voting:** several versions of the plate picture, and several frames of a video, vote. If they disagree, the confidence drops. Below 50% the box stays empty and the officer types the number.

## 7. Why an officer must confirm every alert

- **In:** the alert with its pictures. **Out:** confirmed or rejected, with the officer's name.
- **Why:** the models make mistakes, and a mistake here accuses a real person. The app also can't know the exceptions, such as a free left turn on red, or a Sikh rider in a turban, who is exempt from the helmet rule. Every decision goes into a history where later changes can be noticed.

## Ten interview questions

1. **What did you build and what did you reuse?** The detection and reading models are ready-made open models: D-FINE, DINOv2, YOLOv9 tiny and Awiros ANPR-OCR. This project's own work is the helmet classifier, the rules, the plate format search, the two-line plate handling and the app. I made it with AI coding tools.
2. **Why not train one model for everything?** There were few labelled pictures, and it has to run without a graphics card. Separate steps can also be tested and replaced one by one.
3. **How did you test the helmet classifier fairly?** Pictures were split into five groups. Each group was judged by a classifier that had not seen it, and heads from one picture stayed together.
4. **How good is the plate reader?** On a second set of 294 different plates, 94% of the one-line plates and 84% of the two-line plates were read exactly right. The model's authors trained on public pictures, so some may have been in its training. I expect less on a new camera.
5. **What does "89% sure" mean?** It is the chance of the weakest character, lowered when the votes disagree. It is a warning sign, not a promise.
6. **What if two vehicles pass close together?** The tracker can mix them up. It compares position, speed, size and type, but not looks.
7. **Is the evidence safe from changes?** Changes can be noticed, not prevented. Each picture has a fingerprint, and each history line includes the one before. Someone with full access to the computer could rebuild it all.
8. **What is weakest today?** Wrong side was tested only with drawn scenes, red light on one video from outside India, and the live camera with a simulated one. Triple riding was right in 16 of 24 photos.
9. **How fast is it?** On my laptop (Intel Core Ultra 5 225H, on battery) one photo takes 1.8 to 2.2 seconds, and the first one 4.4 to 4.7 seconds because the models load.
10. **Could the police use it tomorrow?** No. It needs tests on their own cameras, legal approval, access to the government owner database and signed certificates for the evidence.

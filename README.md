# Local Face Match

A small C++ desktop program for **consent-based, local face matching**. It takes frames from a webcam, compares detected faces against photos that you explicitly enroll, and shows a live label in an OpenCV window.

It is deliberately local-first: camera frames, enrolled face crops, the registry, and the trained model stay in `data/` on the computer. Those files are ignored by Git.

Use this only with each person's informed consent. It is not suitable for surveillance, access control, security decisions, or decisions about a person. Test in the lighting and camera position you expect to use; recognition can be wrong.

## What it includes

- A webcam/camera preview with face boxes and `Unknown` fallback
- Add, remove, and list enrolled people from the command line
- Multiple enrollment photos per person for better matching
- A local OpenCV LBPH model retrained automatically after every change
- No cloud services or telemetry

## Install dependencies (macOS)

Install CMake and OpenCV:

```bash
brew install cmake opencv
```

Homebrew's OpenCV package contains the Haar cascade file used for face detection. Find its location:

```bash
find "$(brew --prefix opencv)" -name haarcascade_frontalface_default.xml
```

Copy the resulting path; the commands below refer to it as `CASCADE`.

## Build

```bash
cmake -S . -B build
cmake --build build
```

The executable will be `build/local-face-match`.

## Enroll people

Start with 5–15 well-lit photos per person, with one face clearly visible in each photo.

```bash
CASCADE="/path/to/haarcascade_frontalface_default.xml"
./build/local-face-match --cascade "$CASCADE" add "Alex" ./enrollment/alex-1.jpg ./enrollment/alex-2.jpg
./build/local-face-match --cascade "$CASCADE" list
```

Adding the same name later appends photos to that person. The program detects and stores only the largest face from each supplied image.

## Use the camera

```bash
./build/local-face-match --cascade "$CASCADE" camera
```

Press **Q** or **Esc** to stop. On first use, macOS will ask for camera permission. If your external camera is not device `0`, use `--camera-index 1` (or another index).

LBPH distance is lower for closer matches. To make matching stricter, lower the threshold from its default of `65`:

```bash
./build/local-face-match --cascade "$CASCADE" camera --threshold 50
```

## Edit the enrolled database

```bash
./build/local-face-match --cascade "$CASCADE" remove "Alex"
./build/local-face-match --cascade "$CASCADE" retrain
```

`remove` deletes the locally stored crops and retrains the model. Do not hand-edit `data/people.tsv` while the app is running. To erase all local biometric data, close the app and delete the specific `data/people.tsv`, `data/photos/`, and `data/model.yml` files.

## Project layout

```text
src/main.cpp       application source
data/              local runtime data (not committed)
CMakeLists.txt     build configuration
```

## Before publishing

- Confirm the `data/` directory contains no enrolled faces or model before committing.
- Add a license and a privacy notice appropriate to your users and location.
- For a real product, replace this prototype's Haar/LBPH pipeline with a tested consent and retention workflow, encrypted storage, access controls, audit logs, and accuracy/fairness evaluation.

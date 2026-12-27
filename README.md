# Finger joint tracker

A small OpenCV program for a side-profile view of one finger. It places five
trackers and measures the angle at each joint.

```
palm ref ---- MCP ---- PIP ---- DIP ---- tip
                ^       ^       ^
              MCP     PIP     DIP
```

- `palm ref` is a point behind the knuckle along the hand. It is not a joint.
  It gives the MCP angle a palm-side direction to measure against.
- `MCP`, `PIP`, `DIP` are the three finger joints.
- `tip` is the fingertip and gives the DIP angle its end direction.

The program reports **flexion** at each joint: `0 deg` is straight, and larger
values are more bent. It also writes the raw included angle to the CSV. Angles
are unsigned 2D angles, so a bend to the left and the same bend to the right
give the same value.

## Install

Use Python 3.9 or newer on a machine with a display.

```bash
python -m pip install -r requirements.txt
```

## Run

```bash
# Webcam, usually camera 0
python finger_tracker.py --source 0

# Video file
python finger_tracker.py --source finger.mp4

# Single side-profile photo
python finger_tracker.py --source finger.png
```

Put colored dots on the finger. Use three colors in this layout:

| Marker | Place on |
| --- | --- |
| Red | `palm ref`, behind the knuckle on the palm side |
| Green | `MCP`, `PIP` and `DIP`, one on each joint |
| Blue | `tip`, on the fingertip |

The program identifies each marker by its color, so the finger can move,
rotate or bend freely. The three green dots are sorted along the finger from
the red dot to the blue dot.

If you use only green dots (five green dots, no red or blue), the program
orders them left to right instead. In that case the palm-side dot must be on
the left of the frame; add `--reverse-dots` if it is on the right.

With a webcam, the window first shows the live camera. Get your hand in
position, then press `Enter` or `Space` to freeze the frame. With a video
file, the window freezes on the first frame.

On the frozen frame, the five points are placed automatically from the
markers. Press `Enter` or `Space` to start tracking. During tracking the
markers are detected again on every frame, so fast motion does not lose
them; optical flow covers any frame where a marker is hidden. To place the points by hand
instead, press `R`, then click them in this order:

1. `palm ref`
2. `MCP`
3. `PIP`
4. `DIP`
5. `tip`

| Key | Action |
| --- | --- |
| `Enter` or `Space` | Freeze the webcam frame; start tracking (auto or manual points) |
| Left click | Add the next point (manual mode) |
| `R` | Clear the auto points and click them by hand |
| `Q` or `Esc` | Quit |

The window stays open while the video or webcam runs. Press `Q` or `Esc` to
stop early and still save what was processed.

The program writes:

- An annotated image or video, with the trackers, angle arcs and angle values.
- A CSV file with one row per processed frame.

By default both files go next to the source file. For a webcam they go in the
current folder as `finger_tracked.mp4` and `finger_angles.csv`.

Use `--output` and `--csv` to choose different paths:

```bash
python finger_tracker.py --source finger.mp4 --output result.mp4 --csv angles.csv
```

Without a display window, the program uses the colored markers automatically.
You can also give the five points directly with `--points`:

```bash
python finger_tracker.py --source finger.mp4 --no-display --points "95,300;180,302;245,304;285,322;320,360" --output result.mp4 --csv angles.csv
```

Point order is always `palm ref, MCP, PIP, DIP, tip`, in image pixels.

## CSV columns

- `frame`, `time_s`
- `MCP_flexion_deg`, `MCP_included_deg`
- `PIP_flexion_deg`, `PIP_included_deg`
- `DIP_flexion_deg`, `DIP_included_deg`
- For each landmark: `<name>_x`, `<name>_y`, `<name>_tracked`

`<name>_tracked` is `1` when the tracker is good and `0` when it is lost.
Angles that need a lost point are left blank. The included angle is the angle
between the two finger segments at the joint: straight is `180 deg`.

## How tracking works

Each point is tracked independently with Lucas-Kanade optical flow between
frames. A forward-backward check rejects a point if it does not return to its
starting position. Lost points turn red and stay lost for the rest of the run.
Re-run the program and place the points again to recover.

Optical flow needs visible detail around each point. For best results:

- Keep the finger flat to the camera. A 2D side view measures the projected
  angle, not the true 3D angle.
- Keep the finger fully in frame and do not cover it with another finger.
- Keep the camera fixed and use steady, even lighting.
- Put each tracker on a visible joint center or edge. Very smooth, flat areas
  are harder to track. A rendered CAD side view with edges or shading at the
  joints tracks better than a blank silhouette.
- Re-run after changing the camera position, background or finger setup.

## Check the math

The angle math has unit tests that do not need OpenCV:

```bash
python -m unittest test_geometry -v
```

## Limits

- Landmarks are placed by hand. There is no automatic joint detection.
- A single camera gives 2D angles. Use more cameras or 3D markers if you need
  angles outside the camera plane.
- A lost point is not reacquired automatically.
- The annotated video is re-encoded. On Windows, if the video writer cannot
  open an output path, use a simple ASCII path such as `result.mp4`.

# Proportions

A web app that checks the body proportions of people in images. It was built
to spot AI-generated people whose proportions look unnatural: heads too small
or large for the body, over-long legs or arms, stretched images.

For each image it detects whether a person is present, measures the body from
pose keypoints, compares a set of ratios with what real photographs show, and
gives a 0-100 score. Several images can be loaded and ranked against each other.

The analysis runs in the visitor's browser. Images never leave their device,
and the server only hands out files.

## Quick start

Requires [uv](https://docs.astral.sh/uv/).

```sh
uv sync
uv run proportions          # then open http://127.0.0.1:8000
```

The first start downloads the pose models (670 MB, into `~/.cache/rtmlib`) and
the browser runtime (30 MB, into `~/.cache/proportions`).

The first time the page is opened, the browser downloads the models from the
server and stores them; the header shows the progress. Later visits are ready
in a few seconds. The header then shows where the analysis runs:

- **GPU**: the browser supports WebGPU (current Chrome and Edge). About 1 s per
  image on a laptop.
- **CPU**: WebAssembly fallback for other browsers. About 2 s per image with
  several threads, about 3 s per person with one.

Adding `?backend=wasm` to the address forces the CPU fallback, which helps if a
graphics driver gives trouble. Options: `uv run proportions --host 0.0.0.0 --port 9000`.

## Hosting

The app is a static site, so any web server can host it; no Python is needed
on the server.

```sh
uv run proportions export site/                       # 700 MB, including the models
rsync -a --delete site/ user@server:/var/www/proportions/
```

Example [Caddy](https://caddyserver.com) configuration, which also obtains the
HTTPS certificate:

```
proportions.example.com {
    root * /var/www/proportions
    file_server
    header {
        Cross-Origin-Opener-Policy same-origin
        Cross-Origin-Embedder-Policy require-corp
    }
}
```

- **HTTPS is required.** Without it browsers disable WebGPU and model storage.
- **The two headers** let the CPU fallback use several threads. The site works
  without them, more slowly on browsers without WebGPU.
- **Every new visitor downloads 670 MB once.** The server needs disk space and
  bandwidth, but almost no CPU or memory.
- **Updating:** export and copy again. If the models changed, browsers fetch
  the new ones automatically.

## Using the app

- **Add images** with the button, by dropping files on the page, or by pasting.
  Images added while the models are still loading are analysed as soon as they
  are ready.
- **Details** shows the detected skeleton, a verdict and score, and each ratio
  with its typical range. Hover a ratio to see on the image what is measured
  (numerator in cyan, denominator in orange). If several people are in the
  image, pick one with the Person buttons.
- **Compare** ranks all loaded images by score and shows every ratio side by
  side. It can be exported as CSV.
- **Reference** selects the age group to compare against: Adult (default) or
  one of six child and teen bands. If another reference fits an image much
  better than the selected one, the app says so.

### Reading the result

| Term | Meaning |
|---|---|
| Score | 100 means every ratio sits at the centre of real photos. 50 is the edge of what 95% of real photos show. |
| Typical / Unusual / Atypical | The image deviates less than 90% / more than 90% / more than 99% of real photos. |
| Ratio status | Typical is within about 95% of real photos; Unusual is beyond that; Atypical is beyond about 99%. |
| Inconclusive | The value deviates in a direction the pose alone could explain, so it is not counted. |
| "high only" / "low only" | The pose or framing may have shortened one of the two lengths, so only a deviation in the other direction counts. |
| Ratios judged | How many ratios the score rests on. A high score resting on few ratios is weak evidence. |

A flagged image is a reason to look closer. It is not proof that an image is
generated, and a typical result is not proof that it is real.

## What is measured

| Ratio | Definition | Shown when |
|---|---|---|
| Height in heads | body height / head height (chin to top of head) | full body |
| Shoulder width / head height | distance between shoulder joints / head height | always |
| Head width / head height | face width at ear level / head height | always |
| Neck length / head height | chin to shoulder line / head height | always |
| Shoulder width / torso | shoulder width / shoulder-to-hip length | always |
| Hip width / shoulder width | distance between hip joints / shoulder width | always |
| Leg length / height | hip to floor along the leg / body height | full body |
| Thigh / lower leg | hip-to-knee / knee-to-ankle | legs visible |
| Arm length / height | shoulder to wrist along the arm / body height | full body |
| Upper arm / forearm | shoulder-to-elbow / elbow-to-wrist | always |
| Hand length / head height | wrist to middle fingertip / head height | hand open |
| Torso / head height, Arm length / torso | stand-ins for the height-based ratios | upper body only |

Lengths are measured along the body (segment by segment), so bending a joint
within the image plane does not change them.

## How it works

1. **Detection and keypoints.** A person detector (YOLOX) finds people. Two
   pose models run on each: RTMPose Halpe26 for body joints and the top of the
   head, and RTMW3D whole-body for the chin, face width, fingers and a depth
   estimate. A body joint must be confirmed by both. In the browser the models
   run with onnxruntime-web inside a Web Worker.
2. **Reference ranges come from real photographs, not textbooks.** Pose
   keypoints sit at joint centres, not at the bony landmarks used in
   anthropometry, so textbook proportions do not apply directly: adults measure
   about 8.0 heads tall in survey data but 7.3 through this pipeline. The adult
   reference is therefore calibrated on what the pipeline measures on 529
   upright, fully visible adults in COCO photographs. Each ratio has a separate
   tolerance for values below and above the centre.
3. **Children.** Each adult centre is scaled by how that ratio changes with age
   in individual survey records of 3,900 children (AnthroKids 1977). For
   example, height in heads runs from 5.5 at age 2-3 to 8.0 in young adults.
4. **Foreshortening can only shorten.** A limb pointing towards the camera
   looks short, never long. So when the pose may have shortened a length (arms
   not hanging, person not standing upright, head touching the image edge), a
   ratio is judged only in the direction foreshortening cannot explain. Raised
   arms can be found too long but not too short.
5. **Cut-off bodies.** Joints that hug the image edge are treated as cut off
   rather than measured, because pose models invent a position for them.
6. **Score.** The three largest deviations are combined and compared with the
   same statistic computed on the real calibration photos, using only the
   ratios available for this image.

## Accuracy

Measured with `scripts/evaluate.py` on real photographs (adult reference).

**False alarms on real people**

| Real photos | Typical | Unusual | Atypical |
|---|---|---|---|
| Upright adults (calibration set, n=530) | 87.9% | 10.9% | 1.1% |
| Other poses: sitting, crouching, action (n=675, not used for calibration) | 83.3% | 11.7% | 5.0% |
| Adults cropped at mid-thigh, hips, or bust (n=300 each) | 86-89% | 10-13% | 1.4-2.0% |
| Child-proportioned people against the adult reference (n=164) | 39.0% | 31.7% | 29.3% |

The last row is intended: children do not have adult proportions. Against
their best-fitting child reference, 73% of them are typical.

**Sensitivity to distortions.** Real photos of 300 standing adults were
distorted in a controlled way. "Flagged" is Unusual or Atypical; undistorted,
14% are flagged.

| Distortion | Flagged | Original ranked above its distorted copy |
|---|---|---|
| Head x0.65 (small head) | 94% | 97% |
| Head x1.6 (large head) | 92% | 96% |
| Head x1.4 | 75% | 92% |
| Head x0.8 | 49% | 89% |
| Legs x1.6 | 81% | 92% |
| Legs x1.4 | 56% | 84% |
| Legs x1.25 | 26% | 77% |
| Legs x0.65 | 57% | 70% |
| Torso x1.3 or x0.7 | 32% | 78-80% |
| Image stretched vertically x1.25 | 21% | 79% |
| Image squashed vertically x0.8 | 42% | 83% |

**Browser versus Python.** The analysis exists twice: in Python (used for
calibration and for the numbers above) and in JavaScript (what the page runs).
On 58 photographs with 108 detected people, the browser (WebGPU) and Python
(CPU) gave the same measurements, notes and verdict for every person; 58 of 60
scores were identical and two differed by one point. At keypoint level the
browser matches Python on 98.6% of keypoints exactly, the rest differing by one
step of the model's coordinate grid. For comparison, Python on a GPU and Python
on a CPU agree exactly on 88%.

## Limitations

- **Large first download and a recent browser.** Each visitor downloads 670 MB
  once. It was tested in Chromium (WebGPU and WebAssembly); other browsers and
  phones are untested.

- **Only large deviations are detectable.** Real photos already vary by 6-12%
  in these ratios because of anatomy, camera angle and lens. A distortion has
  to exceed roughly 25-40% to be flagged reliably. Head size is detected best;
  the split between torso and legs is detected worst, because pose models place
  the hip where a normal body would have it.
- **Ranking is more sensitive than flagging.** Comparing several images of
  similar framing is the most reliable use.
- **Camera angle matters.** A low viewpoint lengthens legs and shrinks the
  head; a high viewpoint does the opposite. The tool cannot tell this from
  anatomy.
- **Pose limits what can be judged.** For sitting, crouching or turned people
  several ratios become inconclusive. Standing, front-facing, full-body images
  with the arms down give the most information.
- **Not covered:** hands and fingers in detail, faces, extra or missing limbs,
  stylised characters, and loose clothing that hides joints.
- **The adult calibration set is COCO.** It is in-the-wild photography with an
  unknown mix of ages, sexes and body types, and children were removed
  statistically rather than by label.
- **Child references are derived**, not measured through the pipeline, from US
  survey data collected in the 1970s.

## Reference data and licences

- Code: MIT, see [LICENSE](./LICENSE). The models and datasets below have
  their own terms.
- Calibration: [COCO 2017](https://cocodataset.org) keypoint annotations and
  photographs. Only derived statistics are included in this repository.
- Age scaling: Snyder et al. 1977, *Anthropometry of Infants, Children and
  Youths to Age 18 for Product Safety Design*, individual records republished
  by NIST as [AnthroKids](https://math.nist.gov/~SRessler/anthrokids/).
- Adult cross-check: [ANSUR II](https://www.openlab.psu.edu/ansur2/) (2012).
- Hip joint centre from pelvis width: Hara et al. 2016.
- Models: [rtmlib](https://github.com/Tau-J/rtmlib) (Apache-2.0) with YOLOX,
  RTMPose and RTMW3D weights. Some weights were trained on datasets with
  non-commercial terms (for example COCO-WholeBody). A hosted site hands these
  weights to every visitor, so check those terms before hosting it publicly or
  using it commercially.
- Browser runtime: [onnxruntime-web](https://www.npmjs.com/package/onnxruntime-web)
  (MIT), downloaded at a pinned version and checked against a checksum.

## Development

```sh
uv run pytest                               # Python tests
node --test tests/js/                       # JavaScript tests (Node 18 or later, no packages needed)
```

The JavaScript engine must give the same results as the Python package. Both
are tested against `tests/fixtures/parity.json`, which holds inputs and the
results Python computes. After changing the analysis in Python, regenerate it
and make the JavaScript tests pass again:

```sh
uv run python scripts/build_parity_fixture.py
```

Constants, ratio definitions and reference ranges are not duplicated: the
browser reads them from `data/spec.json` and `data/reference.json`, which are
produced from the Python package.

The server also offers the Python analysis over HTTP (`POST /api/analyze` with
an image as form field `file`). The page does not use it; it is there for
scripting and for comparing the two implementations. It runs on an NVIDIA GPU
when one is available (`PROPORTIONS_DEVICE=cpu` forces the CPU).

To rebuild the reference ranges (downloads about 750 MB into `.cache/`, which
is not part of the repository):

```sh
uv run python scripts/prepare_data.py             # survey files, COCO annotations and photos
uv run python scripts/build_anthro_tables.py      # age scaling  -> data/anthro_tables.json
uv run python scripts/build_calibration_cache.py  # pose keypoints for the calibration photos
uv run python scripts/calibrate.py                # reference    -> data/reference.json
uv run python scripts/evaluate.py                 # the accuracy tables above
```

Layout:

- `src/proportions/static/`: the page, and `engine/` with the browser analysis
  (`vision.js` image and tensor steps, `pipeline.js` detection and pose,
  `measure.js`, `scoring.js`, `analyze.js`, `models.js` model download and
  storage, `worker.js`).
- `src/proportions/`: the Python reference (`pose.py`, `measure.py`,
  `ratios.py`, `reference.py`, `scoring.py`, `analyze.py`), `web.py` (site
  export) and `server.py` (local server and API).

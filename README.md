# Beyond Lens

[Open the live try-on studio](https://uki-lens.vercel.app/)

Try on eyewear from a product catalogue, compare frames on the same face, and inspect the hinges and arms from either side. Beyond Lens combines facial landmarks, portrait synthesis and projection of the original catalogue photographs.

[Run locally](#run-locally) · [Catalogue layout](#catalogue-layout) · [GPU handoff](hosted/GPU-HANDOFF.md) · [Engineering evidence](docs/engineering-evidence.md) · [Tests](#tests)

**Browser preview** fits ten original designs to the current photo in one comparison grid. Upload a photo or use the camera. For the 60° comparison, supply a front photo and both side photos. The preview estimates the actual turn and flags angles outside 55–65°. Your photos stay on your device. **Remember frame** saves only a design name in this browser until you choose **Forget** or clear site data. No GPU service is connected.

**Full local application** uses a catalogue and can generate additional views. The following modes are available locally.

| Experience | Photos | What you see |
| --- | --- | --- |
| Standard | One front photo | Front and two generated turns, with up to ten frames per run |
| Standard with real sides | Front, left and right | The three supplied views with the same product fitted to each |
| Wider turns | One front photo | A second pair of estimates for one selected frame |
| 60° inspection | Front, left and right | One frame, both profiles, measured angles and close-ups when available |

**60° is a target.** The application uses each side photo to estimate a deeper turn. It can use a verified side directly if the angle is already close enough. Check the source and angle labels on the result. A hidden ear, unseen features and physical fit are estimates.

## Run locally

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). A CUDA-capable NVIDIA GPU is recommended for generated turns. The first run downloads model assets and checks their hashes. No API key is required.

1. Clone this project and open the directory containing `run.py`.
2. Supply at least one product photograph as shown below. Use a catalogue you have permission to process.
3. Launch the local app and open [127.0.0.1:8765](http://127.0.0.1:8765/).

```sh
uv run --locked python run.py --data "../new_data" --deep-turns --economy
```

Upload a photo or use the camera, select a frame, then choose **Try on frames**. For a profile inspection, choose **Add photos for 60°**. Face the camera for the front photo and turn about 25° to your own left and right. Keep your nose, eyes and chin in frame. Use **Preview 60° turns** with one frame selected.

## Catalogue layout

```text
new_data/
├── PID/
│   └── 101/
│       ├── front.png       Straight-on frame on white
│       └── temple.png      Optional side view of the same product
└── frame_sizes.csv         Optional dimensions
```

Folder names are numeric product IDs. Use JPEG, PNG or WebP images. A sample row for the optional size table follows.

```csv
pid,frame_width_mm,frame_size_label,temple_length_mm,status
101,136,Medium,142,ok
```

For a file-based run, the command below saves verified portraits and a trace under `runs/`. Treat these files as private.

```sh
uv run --locked python run.py --data "../new_data" --photo "../selfie.jpg" --ids 101
```

## How it works

- [Photo checks](tryon/face.py) look for a single usable face, check pose and exposure, and separate the subject from the background.
- [Portrait synthesis](tryon/studio.py) estimates missing views. [Profile inspection](tryon/deep.py) checks identity, visible-eye placement and facial proportions.
- [Rendering](tryon/render.py) fits the catalogue rim and lenses, then uses [the near eye and ear](tryon/profile_fit.py) to constrain the projected frame angle.
- [Verification](tryon/verify.py) checks likeness, rim visibility, product colour and temple continuity. Inspection results cannot authorize cart or sizing actions.

## Hosting and privacy

The [live site](https://uki-lens.vercel.app/) deploys from GitHub. Pushes to `main` trigger a Vercel production build of the browser preview. Vercel uses `hosted` as the project root and publishes only `hosted/dist`. Keep access to files outside the project root enabled during builds so the build can read the shared fonts and licence.

To reproduce the browser build, use Node.js 22 or later and run the following from the repository root.

```sh
npm ci --prefix hosted --ignore-scripts --no-audit --no-fund
npm run build --prefix hosted
```

The build checks the browser landmark model against a pinned hash and rejects unexpected files in the output directory. The GitHub deployment never starts a GPU worker or opens a tunnel.

The [standalone browser preview](hosted/) uses ten original frame designs and performs landmark fitting on the device. The full Python application uses catalogue photographs and a model worker. For a hosted GPU deployment, follow the [GPU handoff guide](hosted/GPU-HANDOFF.md). The operator controls the worker and must disclose where uploaded photos are processed. The worker runs until manually stopped unless a time limit is configured.

This source release excludes private catalogues, portraits, credentials, evaluation inputs, generated results, tunnel state and model weights. Keep those files out of Git and out of static hosting directories. [Third-party notices](NOTICE) describe the underlying components.

## Tests

```sh
uv sync --locked --group dev
uv run --locked python -B -m unittest discover -s tests -q
node --test tests/browser-preview.test.mjs tests/web.test.mjs tests/gpu-build.test.mjs tests/gpu-routes.test.mjs
```

Use Node.js 22 or newer for the JavaScript tests. Automated tests cover software behaviour. A quality or cost comparison also needs representative inputs, a measured runtime and a declared hourly rate. See [the evaluation tools](eval/) for offline experiments.

## Contributors

- **Kanak** built the portrait and fitting pipeline, verification and storefront integration.
- **Pulkit** defined the shopping flow, sizing guidance and evaluation criteria.
- **Aadityaa** built the storefront and demo cart and designed the product experiment.

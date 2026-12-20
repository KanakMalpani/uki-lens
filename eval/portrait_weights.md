# Local portrait decoder experiment

## Paired profile experiment

The new experiment starts from the verified LivePortrait base. It uses real
front and turned images from these two version 1 Kaggle archives.

| Archive name | Source | Kaggle licence label |
| --- | --- | --- |
| `indian104.zip` | [s4m0707, Face detection and recognition](https://www.kaggle.com/datasets/s4m0707/face-detection-and-recognition) | MIT |
| `south24.zip` | [gunarakulangr, South Indian Celebrity Dataset](https://www.kaggle.com/datasets/gunarakulangr/south-indian-celebrity-dataset) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |

Images are cropped, aligned and measured locally. These are celebrity photos
from different shoots. Their labels and licence metadata do not establish
representativeness, individual consent or commercial clearance. No training
images are included in this repository.

Place both archives under a new ignored working directory. Preprocessing
verifies SHA-256 and selects distinct, single-face images in each folder.
It estimates yaw and filters for visible eyes, image scale, sharpness,
similarity and eyewear. Likely cross-folder repeats are excluded before
partitioning. The two training commands are independent and can share the
same pair files. Run them sequentially on a small GPU.

```powershell
$pairs = "data/tmp/indian-weights/paired"
python -m eval.paired_faces $pairs "$pairs/data"
python -m eval.paired_motion "$pairs/data" "$pairs/motion"
python -m eval.paired_decoder "$pairs/data" "$pairs/decoder"
python -m eval.native_compare $pairs "$pairs/decoder/checkpoint" "$pairs/direct-preview" --split examples --example 101 "C:/path/to/selfie.jpg"
```

The decoder learns from the measured contrast of corresponding regions
around the near eye, jaw and cheek. Subjects can have different lighting,
expressions and camera distances. This is why no direct pixel alignment is
assumed between the original front and independent side photo. The reported
loss is the absolute log ratio of local contrast. The validation partition
selects edit strength. Input and output filters stay unchanged.

The separate motion fit estimates depth changes from visible jaw and eye
landmarks on actual paired sides. It remains opt-in with `--motion` because
its validation geometry errors increased. Use `--lock-pose` for the optional
guarded decoder comparison. Add `--previous data/tmp/indian-weights/fit/detail/full`
to use the earlier guarded checkpoint as the before image. Otherwise the
before image uses original LivePortrait weights.

## Local 55–65° experiment

First run the paired preprocessing and paired decoder commands above. Keep
both archives and the original split. Place two more unmodified archives
in `data/tmp/indian-weights/wide`. Use these Kaggle versions and filenames.

| Local name | Dataset | Version | Kaggle licence label |
| --- | --- | --- | --- |
| `bolly.zip` | [Bollywood Celebrity Dataset](https://www.kaggle.com/datasets/rpjinu/bollywood-celebrity-dataset) | 1 | MIT |
| `indfn.zip` | [Indian Celebtities Face Recognition](https://www.kaggle.com/datasets/sudhanshu2198/indian-celebtities-face-recognition) | 3 | Apache-2.0 |

The same limitations on source rights and representation apply. The
offline comparison reads the original file once for both runs. Pass the
camera original or the JPEG stream extracted directly from the PDF. Using
screenshots of results would introduce resampling and pre-existing frames.
Each output directory must be new.

```powershell
$pairs = "data/tmp/indian-weights/paired"
$wide = "data/tmp/indian-weights/wide"
python -m eval.wide_pairs $pairs $wide "$wide/data"
python -m eval.wide_restore "$wide/data" "$wide/restore"
python -m eval.paired_decoder "$wide/data" "$wide/decoder" --wide
python -m eval.wide_compare $wide "$wide/preview" --example 101 "C:/path/to/source.jpg" --example 102 "C:/path/to/second.jpg"
python -m eval.wide_compare $wide "$wide/held-out" --split test
```

In the local run, estimated absolute yaw of 55–65° matched 24 of 128 pairs.
The extra 16 came from the two new archives (seven each) and rescanning the
South Indian archive (two). The split contained 16 such pairs for training,
four for validation and four for testing. Estimated yaw, folder labels and
similarity checks can all be wrong. Real references may have different
expressions. The 16-person rendering check includes people with shallower
references and scores only the views returned by both versions. Count
incomplete requests and their cost separately.

The decoder used 14 qualifying wide pairs at four times the usual weight.
The restoration network used 12 sharp wide targets plus other real patches.
Its blur test uses synthetic degradation. This measures recovery from known
blur, while the try-on test measures visible landmarks and local contrast.
Contrast can increase from noise. Inspect the unframed PNGs and final JPEGs.

By default, both variants select poses with the previous paired checkpoint.
The candidate reuses those activations for the new RGB projection. It also
tests luminance recovery, local eye and jaw contrast and a separate bounded
mouth correction against the source. A retouched mouth uses its own pixels
instead of an unregistered projection. Failed checks keep the previous
render. The comparison therefore measures the combined pipeline. The
motion network is unchanged. No application checkpoint is replaced.

### Local recovery and photographic comparison

Run from the same environment, using the original JPEGs as inputs. The
quality switch uses the last paired wide-angle pipeline as the before
image. The candidate adds changes to rendering and quality control on the
same weights. It leaves the served configuration alone.

```powershell
python -m eval.wide_compare $wide "$wide/recovery-test" --quality --split test
python -m eval.wide_compare $wide "$wide/recovery-validation" --quality --split validation --candidate-only
python -m eval.wide_compare $wide "$wide/recovery-examples" --quality --example 101 "C:/path/to/first.jpg" --example 102 "C:/path/to/second.jpg"
```

Each side goes through the usual projection and verification. If a side
is missing, at most two more renders try an intermediate pose or a
different crop of the original single selfie. A tighter crop borrows
shoulder and hair context from the same direction of the first batch.
The progress of a successful side never depends on accepting the other.
The measured angle is reported even when it falls below 55°. Requests for
65° or with three real inputs do not enter this recovery path.

The photographic comparison preserves the neutral or coloured catalogue
lens gradient, uses local scene light for transmission, and verifies the
result with the frame in place. The extra detail pass checks both the
original and the previously accepted expression and likeness. Save the
unframed PNGs for visual review. Contrast also responds to noise and
cannot establish that new physical detail was recovered.

The 16-case split was used to diagnose and tune these retries. It is a
regression set for this change. The separate 15-person validation split
was used during earlier model selection. Neither establishes population
accuracy. The local cost estimate uses the warm engine's wall time for
all requests, including failed ones, divided by the number of complete
sets. With the configured hourly price of USD 1.861, INR 92.41 per USD
and 60% utilization, each second costs about 7.962 paise. Loading model
weights, reading the catalogue into cache, network transfer and offline
diagnostics are excluded.

## Earlier single-photo experiment

This experiment trains the existing LivePortrait RGB projection on the
[Indian actor photo collection on Kaggle](https://www.kaggle.com/datasets/nagasai524/indian-actor-faces-for-face-recognition).
It does not require a demographic label at inference. Only the weights of
`conv_img.0.weight` change. The verified original stays in `data/models/live`.
The app and public endpoints keep using the original.

## Compare a local photo

Run from the repository root with the project environment activated.
Use a new output directory for each command. The catalogue, verified base
models and trained checkpoint are required. The training archive is optional
for this comparison.

```powershell
$work = "data/tmp/indian-weights"
python -m eval.native_compare $work "$work/fit/detail/full" "$work/my-preview" --split examples --example 101 "C:/path/to/selfie.jpg" --lock-pose
```

Repeat `--example PID PATH` for additional photos. Open `v0` for original
renders and `v1` for the candidate. Each numbered folder contains the front,
then the two side views as JPEGs and their unframed PNGs. Check `scores.json`
for missing views, actual fitted yaw and costs.

With `--lock-pose`, the unchanged model selects camera pose and fitting
landmarks. Both sets of projection weights run on the same activations.
Only supported luminance differences on the visible face can reach the
output. A strength of zero retains the base view. The original is rechecked
if a corrected view fails projection. Omitting the flag runs the edited
checkpoint directly for every pose decision. This can change the chosen
angle or cause a previously accepted side to fail.

## Reproduce training

Place the version 6 archive in a fresh ignored folder as
`kaggle-actors-v6.zip`. The preparation step verifies its digest. Keep
photos, split files, scores, checkpoints and all outputs local.

```powershell
$work = "data/tmp/portrait-reproduction"
python -m eval.kaggle_faces "$work/kaggle-actors-v6.zip" "$work/faces"
python -m eval.native_decoder "$work/faces" "$work/fit/detail" --texture-prior .14
python -m eval.native_compare $work "$work/fit/detail/full" "$work/validation" --split validation
python -m eval.native_compare $work "$work/fit/detail/full" "$work/test" --split test
python -m eval.native_compare $work "$work/fit/detail/full" "$work/test-fixed" --split test --lock-pose
```

The split uses distinct actor folders. Fine-detail reconstruction compares
the output to its own aligned source at the same pose. The dataset has no
matched 60° references. Side metrics compare to the front using a landmark
detector and a likeness model. Contrast gains do not establish recovered
facial detail. Include failed cases in completion and wall-time totals.
Inspection attempts can include warnings on accepted profiles. Use the
returned views and completion flag to determine final acceptance.

The benchmark uses a warm local engine. GPU cost is an estimate at 60%
utilization with the project's configured hourly rate and conversion factor.
Wall time includes rejections and excludes loading, network and recording
independent diagnostics. Run comparisons in a separate process because
they temporarily instrument the rendering functions.

# Uki Lens engineering evidence and replay

This is an engineering checklist for the full local application. The public browser preview only fits frames to supplied photos. It runs independently of the GPU worker. These results do not certify Level 5 across all five categories.

**Standard takes one selfie.** It generates two turns and fits up to ten products. The optional **60° inspection** takes a front photo and both sides for one product. It may use a supplied side or estimate a deeper turn. Check the source and measured yaw on each side. A returned image can fall short of the requested angle. A partial result counts as incomplete. Inspection grants no cart or size permissions.

## What has been observed

| Check | Result | Scope |
| --- | --- | --- |
| Local three-photo replay | Three of three frame requests completed in 1.62–1.83 seconds. Both generated sides were in range at estimated turns of 56.6° and 58.7°. Estimated cost was 12.90–14.56 paise per set. | One synthetic practice subject, three products, warm worker. Cost uses local request time at $1.861/hour, ₹92.41/USD and 60% utilisation. No cold start, display time or hosting charges. The worker did not report fallback status. |
| Local Standard probes | All three passed the delivered-image and action-denial checks in 0.94–1.19 seconds each. | One practice sample across three products. No incident was triggered in the live check. Failure recovery was exercised in offline tests. |
| Earlier one-photo replay | Both Standard and Economy delivered 115 of 120 three-view sets within 20 seconds. Accepted p95 was 1.856 s and 1.262 s respectively. | Warm RTX 5050 Laptop GPU. Half the inputs were artificially dimmed. Five retakes stayed in the denominator. These results predate the current profile build. |
| Earlier bridge adjustment | Median absolute horizontal offset fell from 3.41 to 1.76 pixels across 345 matched views. Eight views worsened. | Distance to a nose landmark is a proxy for seating. Physical fit, hidden ear position and uncalibrated face scale remain uncertain. |
| 60° development check | Six complete previews took 2.061–2.311 s each. Estimated compute ranged from 15.66 to 17.95 paise per preview at 60% utilisation. A separate cropped input required a retake. | Warm laptop GPU. Three products shared one synthetic subject, two other cases used generated side inputs and one used three real photos. This small check cannot establish performance on unseen shoppers. |

## Five checks for a release review

1. **Completion.** Try at least three unseen tasks, including uneven lighting and a ten-product shortlist. For an 85% minimum, three tasks require three successes. Record complete tasks and delivered products separately. Count a shortlist as complete only when every requested frame appears in all three views. Retain failed first attempts. Check each turn against the product photo at the same zoom, especially thin rims, exposed ears and loose hair. Record angle error separately. Independent size measurements across five width bands and blind comparisons against the existing experience remain open.
2. **Grounding and memory.** In an ordinary result, follow `evidence` from photo source through catalogue dimensions, projections and allowed actions. The isolated recovery drill blocked a damaged catalogue copy. After restoring the copy and reopening the product database, fresh extraction yielded three portraits and two distinct close-ups. Repeat the drill below. Check isolation with a second product separately.
3. **Verification and recovery.** Inspect the last trace for stage times, estimated spend, identity, pupil coverage, rim continuity and hinge contact. Replay failures first, then repeat the entire matched set to catch lost successes. The local monitor checks delivered pixels and action denial. Require two clean probes after fixing a fault. Automated repair and redeployment remain unproven.
4. **Action safety.** Add an ordinary accepted product to the demo cart. Confirm that the drill denies both a rejected result and an unknown action. Repeat with `--require-review` on a recoverable case such as removed glasses. Verify denial before confirmation and approval only for that product and session. The drill simulates confirmation. No purchase occurs.
5. **Latency and economics.** On the same host, aim for at least 38 of 40 complete pairs in under 20 seconds. Check 20 paise per image and the stricter standard engine limit of 20 paise per set. Measure time through display separately from engine time. Earlier Economy compute averaged 6.412 paise per delivered set including failed work at an assumed $1.861/hour, ₹92.41/USD and 60% utilisation. At 100 million sets this projects to ₹6.412 million before startup, networking, storage, support or optional profiles. Test cost against actual bills. Randomise eligible shoppers before rendering and compare confirmed shortlist additions per assigned shopper and contribution after returns and serving costs. Neither lift nor fleet capacity has been established.

## Replay locally

From the source root, use an isolated catalogue and authorised practice images. Replace the example paths. The 40-pair run needs at least 40 distinct products and 40 photos. Keep images, manifests and traces private.

```sh
uv run --locked python -m eval.recovery_drill --temple-preview --front product/front.jpg --face practice/front.jpg
uv run --locked python run.py --data catalogue --eval --faces portraits --count 40 --out runs/base
uv run --locked python run.py --data catalogue --eval --faces portraits --replay-failures runs/base --out runs/recheck
uv run --locked python run.py --data catalogue --eval --faces portraits --replay runs/base/pairs.jsonl --out runs/candidate
```

Run the last two commands after a change, using fresh output directories. Compare `summary.json` and matched rows in `pairs.jsonl`. The batch evaluator tests standard turns. For profiles, start the app with `--deep-turns`, repeat the same three uploads and product on both builds, and record complete views, side sources, signed angles, elapsed time and compute separately.

For the local monitor, run `uv run --locked python -m eval.monitor --sample 0 --pid PRODUCT` against the running app with a synthetic sample and a numeric catalogue product. Use `--status` to inspect an incident, then `--recheck` after repair. A policy incident requires investigation before acknowledgement. Keep this traffic separate from shopper metrics.

## Repeat the focused checks

Run the local app with `--deep-turns`. For the three-photo check, create a private `runs/profiles.jsonl` file with one object per line. Use a real product ID from your own catalogue. Photo paths are relative to the manifest directory.

```json
{"pid":"123","front":"a/front.jpg","right":"a/right.jpg","left":"a/left.jpg"}
```

```sh
uv run --locked python -m eval.profile_gate runs/profiles.jsonl
uv run --locked python -m eval.recovery_check --case 0 123 --case 0 456
```

The second command requires a configured practice sample. Substitute your two product IDs. Run one monitor process per checkout. When a probe fails, fix the cause, then rerun the same cases and port with `--after-repair`. This confirms the failed cases twice before repeating the whole set. Investigate any unexpected action approval before using the monitor's `--ack-policy` option. Neither check repairs a deployment or promotes code automatically.

# Switch the Beyond Lens GPU host

This procedure applies to a separately authorised GPU deployment. The public GitHub project builds the on-device preview from `hosted/` on pushes to `main`. Keep that project on-device. For the commands below, use a GPU project configured to deploy from the root of its generated stage. A browser build would otherwise replace the GPU storefront on the next push.

The website stays on its existing Vercel domain. A dedicated worker on the operator's computer runs the model. The website routes seven same-origin API paths through a restricted adapter. The model server stays on loopback.

**For an agent on the new computer**, paste the [handoff prompt](GPU-PROMPT.txt) after opening this checkout. The operator should be authorized to process the uploaded photos and use the catalogue. The website explains that photos travel through Vercel and Cloudflare to the operator's machine.

Replace your-project, your-team and the example domain below with values from your own Vercel account before running commands.

## 1. Prepare the new computer

Use Windows or Linux x86-64 with a CUDA-capable NVIDIA GPU, a compatible driver, [uv](https://docs.astral.sh/uv/), Node.js 22 or newer and [cloudflared](https://developers.cloudflare.com/tunnel/downloads/). The deployment operator also needs [Vercel CLI](https://vercel.com/docs/cli) and access to the existing project.

Run from the directory containing `run.py`. Replace the data path with the authorized local catalogue. It must contain `PID/<numeric id>/` product folders directly or under `AI_Tryon_Synthetic_Data`. Use the same catalogue, optional private size CSV and local `data/demo-picks.json` to match the product selection on the previous host. These are separate from the code. The first launch downloads the pinned model files.

```sh
uv sync --locked --group dev
uv run --locked python -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print(torch.cuda.get_device_name(0))"
uv run --locked python -B -m unittest discover -s tests -p "test_gpu*.py"
node --test tests/gpu-build.test.mjs tests/gpu-routes.test.mjs tests/web.test.mjs
```

## 2. Start the worker and its outbound tunnel

Keep the process running in its own terminal. Use a fresh state directory for each launch. All commands below refer to the same session.

```sh
uv run --locked python hosted/gpu_session.py --data "../datasets/tryon" --site https://your-project.vercel.app --state data/host-01
```

An optional `--sizes` accepts the local frame CSV. Use `--tunnel` with the executable path if cloudflared is outside PATH. The launcher owns the worker on 127.0.0.1 port 8776 and the adapter on port 18765. Change them with `--upstream-port` and `--port` if busy. Never open these ports to the network. Omitting `--data` instead connects to a separately managed worker.

Wait for **Connected. Manual stop only.** The GPU host has no scheduled shutdown. Normal visitor sessions still expire. Leave the machine awake and connected. A [Cloudflare Quick Tunnel](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/) is a temporary demo connection. If it exits or the computer restarts, start a new session and repeat the switch.

## 3. Switch the website

Use a second terminal. The first command checks the private tunnel against a random launch ID before building the storefront. It must succeed before deployment. If the operator lacks Vercel access, privately transfer only the generated `route.json` to the project owner via a secure file channel. The owner places it under `data/host-01/` in the same code version and runs this section. Never paste the file into a chat or commit it.

```sh
node hosted/gpu-routes.mjs data/store-01 data/host-01 --check
```

Verify the signed-in Vercel team owns the existing `your-project` project and its production domain. Deploy only the eight files in the generated stage. Treat its `vercel.json` as private deployment configuration. Use a fresh numbered stage for a new route. Do not deploy the repository root, `hosted/` or `data/`.

```sh
vercel deploy --cwd data/store-01 --project your-project --scope your-team --prod --yes
node hosted/gpu-routes.mjs --verify data/host-01
```

The [deployment command](https://vercel.com/docs/cli/deploy) updates the existing site. The final check reads the production catalogue and compares its public launch ID with the private state file. A healthy response from the previous GPU fails this check. Keep the previous host available for rollback until the new one passes. Verify an authorized test selfie, three distinct photos for the 60° preview and an inspection close-up. If verification fails, use the preceding working deployment and investigate before switching traffic again.

## 4. Stop by hand on the GPU computer

```sh
uv run --locked python hosted/gpu_session.py --state data/host-01 --stop
```

Wait for **Offline** on the host. This stops the tunnel, adapter and any worker started by this session. The storefront stays deployed but cannot process new photos without a connected host. Keep private state and stages out of public archives, logs, screenshots and Git. Discard obsolete private copies after the session.

# Deployment runbook

Everything here is free / open source. Three targets: **docker compose** (laptop), **kind/k3d** (local Kubernetes),
**Oracle Cloud Always Free OKE** (Ampere A1 ARM64). Images are multi-arch (amd64 + arm64).

> **Safety.** Orders always require human approval: `aqp rebalance` only creates a `PENDING_APPROVAL` batch while
> `AQP_REQUIRE_ORDER_APPROVAL=true` (the default in every config here; do not change it). The Alpaca adapter is
> **paper-trading only**. Agents and LLM decision providers can never place orders, approve batches, or change risk limits.

## Layout

| Path | Purpose |
|---|---|
| `deploy/docker/Dockerfile` | Multi-stage image (python 3.12-slim, uv, non-root uid 10001, tini, entrypoint `aqp`) |
| `deploy/compose/docker-compose.yml` | Laptop stack with profiles |
| `deploy/helm/aqp/` | Helm chart (`values-local.yaml`, `values-oci.yaml`) |
| `.env.example` | Compose settings (copy to `.env`) |
| `.github/workflows/` | `ci.yml` (lint, types, tests, helm, image build), `release.yml` (tag `v*`) |

## 1. Local: docker compose

```sh
cp .env.example .env            # edit passwords (placeholders are laptop-only)
make compose-up                 # postgres, minio(+bucket), ollama(+model pull), db init, aqp-api
curl localhost:8000/readyz
```

First start downloads `llama3.2` and `qwen2.5:7b` (several GB) via the `ollama-init` container.
Optional profiles (`PROFILES="--profile observability"` or `docker compose ... --profile X`):

| Profile | Services | URL |
|---|---|---|
| `jobs` | one-shot `aqp-ingest`, `aqp-research`, `aqp-rebalance` | `docker compose --env-file .env -f deploy/compose/docker-compose.yml --profile jobs run --rm aqp-ingest` |
| `orchestration` | Prefect server | http://localhost:4200 |
| `tracking` | MLflow (artifacts in MinIO) | http://localhost:5000 |
| `observability` | Prometheus, Grafana, Langfuse (+own Postgres) | :9090, :3000, :3001 |

All ports bind to 127.0.0.1. Stop with `make compose-down` (add `ARGS=-v` to delete volumes).

## 2. Local Kubernetes: kind / k3d

Requires docker, kind (or k3d), kubectl, helm.

```sh
make kind-up                                    # builds aqp:dev, creates cluster, loads image, helm install (values-local)
kubectl -n aqp get pods -w
kubectl -n aqp port-forward svc/aqp-api 8000:80
curl localhost:8000/readyz
kubectl -n aqp create job --from=cronjob/aqp-ingest manual-ingest-1   # run a job now
make kind-down
```

`values-local.yaml` uses small requests, in-cluster Postgres/MinIO, Ollama with `llama3.2` only, and dev-only passwords.
NetworkPolicies need a CNI that enforces them (kind default `kindnet` does not; enforcement is optional locally).

## 3. Oracle Cloud Always Free (OKE, Ampere A1)

Free limits to respect: **4 OCPU + 24 GB RAM total** across A1 instances, 200 GB block storage, 20 GB Object Storage,
OKE *Basic* cluster (control plane free). A VCN-native or flannel cluster both work.

1. **Tenancy.** Sign up at oracle.com/cloud/free (card verification, not charged). Choose a home region with A1 capacity;
   capacity errors ("Out of host capacity") are common, retry or try another availability domain.
2. **Cluster.** Console > Developer Services > Kubernetes Clusters (OKE) > Create cluster > *Quick create*,
   **Basic cluster**, public endpoint, private/public workers as you prefer.
   Node pool: shape `VM.Standard.A1.Flex`, **either 1 node x 4 OCPU / 24 GB or 2 nodes x 2 OCPU / 12 GB**, image Oracle Linux (aarch64),
   boot volume 50 GB. Keep the total at or below the free limits or you will be billed.
   Note: system pods use ~0.3 OCPU / 1 GB; Ollama needs one node with >= 10 GB free (so prefer 2 x 12 GB over smaller splits).
3. **kubectl.** "Access Cluster" in the console gives an `oci ce cluster create-kubeconfig ...` command. Then `kubectl get nodes`.
4. **Image.** Either use the released GHCR image (`ghcr.io/<owner>/aqp:<tag>`, built by `release.yml`; make the package public or create a pull secret),
   or OCIR: `docker buildx build --platform linux/arm64 -f deploy/docker/Dockerfile -t <region>.ocir.io/<tenancy-ns>/aqp:0.1.0 --push .`
   (login with an auth token) and set `image.repository` + `imagePullSecrets`.
5. **Object Storage (optional, recommended).** Create a bucket (e.g. `aqp-bucket`). Profile > My profile > *Customer secret keys* > Generate;
   copy the secret immediately. S3 endpoint: `https://<namespace>.compat.objectstorage.<region>.oraclecloud.com`.
   Use `externalObjectStore` in `values-oci.yaml` with `minio.enabled=false`. `AWS_ENDPOINT_URL`/`FSSPEC_S3_ENDPOINT_URL` are set from `endpointUrl`.
6. **Secrets.** Prefer an existing Secret over values:
   ```sh
   kubectl create ns aqp
   kubectl -n aqp create secret generic aqp-secrets \
     --from-literal=AQP_DB_URL='postgresql+psycopg://aqp:<pw>@aqp-postgres:5432/aqp' \
     --from-literal=POSTGRES_PASSWORD='<pw>' \
     --from-literal=AWS_ACCESS_KEY_ID='<customer-key-id>' --from-literal=AWS_SECRET_ACCESS_KEY='<customer-secret>' \
     --from-literal=GEMINI_API_KEY='' --from-literal=GROQ_API_KEY='' --from-literal=OPENROUTER_API_KEY=''
   ```
   (If you keep in-cluster MinIO also add `MINIO_ROOT_USER` / `MINIO_ROOT_PASSWORD`.) Release name `aqp` gives service `aqp-postgres`.
7. **Install.**
   ```sh
   helm upgrade --install aqp deploy/helm/aqp -n aqp \
     -f deploy/helm/aqp/values-oci.yaml --set existingSecret=aqp-secrets
   ```
   Requests total ~2.9 CPU / 10 GiB at steady state, ~3.4 CPU / 12 GiB with two jobs overlapping (see header of `values-oci.yaml`).
8. **Access.** `kubectl -n aqp port-forward svc/aqp-api 8000:80`, or enable an ingress controller (the free Flexible Load Balancer gives one 10 Mbps LB).

Managed free Postgres alternative: set `postgresql.enabled=false`, put the URL in `AQP_DB_URL` of your Secret (`?sslmode=require`).
(OCI Autonomous Database is Oracle, not Postgres, so it is not compatible.)

## 4. Free LLMs

The runtime routes by `config/llm.yaml`: Ollama first, free API tiers as fallback, and `AQP_LLM_DAILY_BUDGET_USD=0` refuses paid calls.

* **Ollama** (compose `ollama-init`, chart `model-puller` sidecar) pulls `llama3.2` and `qwen2.5:7b`. `llm.yaml` also names
  `qwen2.5:14b` and `qwen2.5-coder:7b`; add them to `ollama.models` / the compose pull command if your hardware allows
  (14b needs ~10 GB RAM; on the OCI profile it will not fit alongside everything else). Missing models simply fall through to the next in the tier.
* **Free API keys (optional):** `GEMINI_API_KEY` (Google AI Studio), `GROQ_API_KEY` (console.groq.com), `OPENROUTER_API_KEY` (free `:free` models).
  Compose: set in `.env`. Kubernetes: keys in the Secret (`secretEnv.*` for chart-created, or `--from-literal` for an existing one).
* GPU: compose, uncomment the `deploy.resources.reservations.devices` block on `ollama`; chart, `--set ollama.gpu.enabled=true`.

## 5. Backups

* Postgres: `kubectl -n aqp exec sts/aqp-postgres -- pg_dump -U aqp aqp | gzip > aqp-$(date +%F).sql.gz`
  (compose: `docker compose ... exec postgres pg_dump -U aqp aqp`). Restore with `psql`. Schedule it from cron/CI; store off-cluster.
* Parquet store: bucket `aqp` (MinIO: `mc mirror`; OCI: lifecycle/replication or `rclone sync`).
* Ollama models are re-downloadable; no backup needed. Block volumes: take OCI boot/block volume backups (free tier includes 5 backups).

## 6. Upgrades

```sh
helm upgrade aqp deploy/helm/aqp -n aqp -f deploy/helm/aqp/values-oci.yaml --set existingSecret=aqp-secrets --set image.tag=0.2.0
```

`aqp db init` runs as a **post-install/post-upgrade** hook Job (`aqp-db-init`) because the in-cluster Postgres, Secret and
ConfigMap do not exist yet during pre-install. It must be idempotent (`CREATE TABLE IF NOT EXISTS`); schema migrations beyond that are the app's responsibility.
Rollback: `helm rollback aqp`. Policy files: edit `config/*.yaml`, run `make helm-sync-config` (CI checks they match), redeploy
(pods roll automatically via a config checksum annotation).

## 7. Troubleshooting

| Symptom | Check |
|---|---|
| `aqp-api` not Ready | `kubectl logs deploy/aqp-api`; `/readyz` needs the DB. Check `aqp-db-init` job and the Secret `AQP_DB_URL`. |
| Pods `Pending` on OKE | Requests exceed node capacity: `kubectl describe pod`; lower Ollama/job requests. |
| Ollama slow / OOMKilled | Use a smaller model; raise `ollama.resources.limits.memory`; A1 CPU inference is slow (expected). |
| `exec format error` | Wrong-arch image. Use the multi-arch GHCR image or build with `--platform linux/arm64`. |
| S3 errors with OCI | Wrong `region`/namespace in the endpoint, or customer secret key lost; path-style addressing is required by OCI (s3fs default works). |
| `ImagePullBackOff` | Private package: add `imagePullSecrets`. |
| Egress blocked | NetworkPolicy allows only DNS, in-cluster backends and public 443. Use `networkPolicy.extraEgress` for anything else (e.g. external Postgres on 5432 is auto-allowed via `externalDatabase.port`). |
| `read-only file system` | The app writes outside `/tmp` and `/app/var`; report as a bug (container FS is read-only by design). |
| Job did not run | `kubectl get cronjob`; schedules are UTC; `concurrencyPolicy: Forbid` skips a run while the previous is active. |

## CI / release

`ci.yml` on push/PR: `uv sync --frozen`, ruff, mypy, pytest (`-m "not network and not llm"`, coverage), helm lint/template for all values files,
multi-arch buildx (no push). `release.yml` on tag `v*`: pushes `ghcr.io/<owner>/aqp:<version>` (amd64+arm64, SBOM + provenance) and the chart to `oci://ghcr.io/<owner>/charts`.
Images are published to `ghcr.io/vtghub/aqp` by the release workflow (it substitutes the repository owner automatically, so forks work too).

## Running locally on Windows (no containers)

`scripts/run_daily.ps1` is the single entry point used by three user-level Windows scheduled tasks
(no admin rights; they run while you are logged on and catch up after sleep via *start when available*):

| Task | Schedule (local time) | What it does |
|---|---|---|
| `AQP Daily` | Mon–Fri 17:30 | incremental ingest (prices, fundamentals, macro), then one rebalance per **ACTIVE** strategy. Skips a strategy whose previous batch still awaits approval; skips everything if ingest fails. |
| `AQP Research` | Sat 09:00 | agentic research cycle (local Ollama models); saves **DRAFT** strategies only |
| `AQP API` | at logon | HTTP API on `127.0.0.1:8000` (no authentication; loopback only) |
| `AQP UI` | at logon | read-only Streamlit dashboard on `http://127.0.0.1:8501` (loopback only) |

Configuration lives in the git-ignored `.env` (SQLite at `var/aqp.sqlite`, Parquet at `var/data`, logs in
`var/logs/<job>_<date>.log`, reports in `var/data/reports/`). SEC requires a real contact email in
`AQP_SEC_USER_AGENT` or EDGAR returns 403.

Nothing is traded automatically. The scripts never activate a strategy and never approve or submit an order:

```bash
aqp strategy list                                   # DRAFT strategies from research
aqp strategy activate NAME --approver human:you     # you decide what may trade
aqp orders list --status pending_approval           # batches created by the daily job
aqp orders show BATCH_ID
aqp orders approve BATCH_ID --approver human:you    # then: aqp orders submit BATCH_ID; aqp orders reconcile
```

### Paper account (`AQP_BROKER=local_paper`)

The local `.env` uses a persistent simulated account stored in the database (`AQP_SIM_INITIAL_CASH`,
default 100,000). It exists because each CLI command is a separate process; the in-memory `sim` broker
(tests, `aqp demo`) would forget approved orders between `submit` and `reconcile`.

* Fills use **real stored bars**: an order is a market-on-open order for the next open that is still in
  the future when you submit (New York clock: submitted before 09:30 ET it can fill that day's open,
  otherwise the next day's). It fills at that bar's open plus 5 bp slippage and 1 bp commission, once the
  bar has been ingested. The daily job ingests, then runs `aqp orders reconcile`, which applies the fills.
* A batch is `SUBMITTED` until its fills land, then `COMPLETED`. While a batch is awaiting approval or
  unfilled, the daily job skips that strategy's next rebalance so it cannot double-order.
* A rebalance that needs no trades is recorded as `COMPLETED` with 0 orders (nothing to approve).
* Symbols that never get another bar (delisted) leave their order open; cancel it manually.
* `AQP_BROKER=alpaca_paper` (with `AQP_ALPACA_API_KEY` / `AQP_ALPACA_SECRET_KEY`) sends orders to Alpaca's
  paper environment instead; the adapter refuses any non-paper host.

Manage the schedule with `Get-ScheduledTask "AQP *"`, `Start-ScheduledTask "AQP Daily"`,
`Disable-ScheduledTask "AQP Daily"`.

### Dashboard

`aqp ui` (or the `AQP UI` task) serves a Streamlit dashboard at <http://127.0.0.1:8501>. It is **read-only**: it opens
SQLite with `mode=ro`, never builds the platform, and approvals stay in the CLI/API. Pages: Overview, Research runs
(every cycle, its themes, factor outcomes and backtest), Factors (status, t-stat vs long-short Sharpe, evaluation
history), Backtests & trials (the multiple-testing count, fold Sharpes), Strategies & orders (batches, orders, breaches,
approvals), Portfolio (equity curve from daily snapshots, positions, fills), Agents & decisions (LLM runs, latency,
decision outcomes) and Data (coverage and ingest history). Install with `uv sync --extra ui`.

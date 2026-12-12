# MVE on Kubernetes

A Helm chart with the same services as [`docker-compose.yml`](../docker-compose.yml). A site chooses one of the two:

| | Docker Compose (`docker-compose.yml`) | Kubernetes (`k8s/mve`) |
|---|---|---|
| Best for | one factory PC, cameras and ejector on the same box | a cluster, or a site that already runs Kubernetes |
| Deploy a new version | copy the source in, restart (`deploy/`) | build an image, `helm upgrade` |
| Hardware (USB cameras, serial board) | `privileged` + `/dev` | same, with the `edge` profile, pod pinned to that node |
| Scale inference | `YOLO_REPLICAS` (DNS round-robin) | `inference.yolo.replicas` behind a Service |
| Data | `DATA_ROOT` bind-mounts | PersistentVolumeClaims, or hostPath under `persistence.hostPathRoot` |

Compose stays the default for sites. The chart does not change anything under `vision_engine/`.

## Layout

```
k8s/
  mve/                     Helm chart
    values.yaml            all settings, documented
    values-edge.yaml       one PC with cameras + GPU (compose on a site)
    values-central.yaml    cluster without cameras (dashboards, trainer, knowledge base)
    values-local.yaml      throwaway test on a laptop
    files/init.sql         copy of timescaledb/init.sql (keep in sync)
    templates/             mve, redis, timescaledb, inference (yolo/math/anomaly), knowledge/ocr/ollama
  local/up.sh, down.sh     one-node k3s inside Docker for testing; removes everything afterwards
```

## Install on a site (edge profile)

Requirements: a Kubernetes node on the factory PC (k3s is enough: `curl -sfL https://get.k3s.io | sh -`), the NVIDIA device plugin if yolo should use the GPU, and the images present on that node:

```bash
# MVE image from the registry (or docker save | ctr images import on an air-gapped site)
sudo k3s ctr images pull registry.monitait.com/monitait/mve:4.0.526
# proprietary inference images never go to a registry: load them by hand
docker save yolo_inference:latest | sudo k3s ctr -n k8s.io images import -

helm upgrade --install mve ./k8s/mve -n mve --create-namespace \
  -f ./k8s/mve/values-edge.yaml \
  --set site=<site-name> \
  --set mve.nodeSelector."kubernetes\.io/hostname"=$(hostname)
kubectl -n mve get pods -w
```

The status page is on the node's port 80, like compose. Data goes under `/mnt/SSD-RESERVE/mve` (change `persistence.hostPathRoot`).

### Moving a compose site over

1. Stop compose: `docker compose down` (keeps the volumes).
2. Point `persistence.hostPathRoot` at the compose `DATA_ROOT`. The chart uses the same subfolders (`raw_images`, `cold_queue`, `volumes/timescaledb`, `volumes/redis`, `volumes/weights`), so the database, images and weights are reused as they are.
3. Copy the two state files from `vision_engine/` into `<hostPathRoot>/volumes/mve_state/` (`.env.prepared_query_data`, `.env.length_state.json`). The live config is in the database anyway; the files are the boot fallback.
4. Install as above. Inference URLs saved in the Inference tab (for example `http://math_inference:4443/...`) keep working through the CoreDNS aliases (`dnsCompat`), because Kubernetes Service names cannot contain `_`. The new names are `yolo-inference`, `math-inference`, `anomaly-inference`.

## What is different from compose

- **One GPU per pod.** Compose gave every inference container `count: all`. The NVIDIA device plugin hands a whole GPU to one pod. Defaults: yolo gets the GPU, math runs on CPU. To share one GPU, enable time-slicing in the device plugin and set `gpu: true` where needed.
- **State files** (`.env.prepared_query_data`, `.env.length_state.json`) live on the `state` volume, not beside the code, because the code folder is replaced on every image upgrade.
- **Health:** the compose healthcheck became the liveness probe with the same rule and timing (restart only when frames are captured but nothing is inferred for 6 minutes). Readiness is `/health`.
- **Single MVE pod**, `Recreate` strategy: never two MVE pods at once (both would open the cameras and the serial board).
- **Knowledge base, OCR and Ollama** are off by default (compose profiles `knowledge` and `embeddings`); switch on with `knowledge.enabled` etc.
- **Secrets:** the database password is a Secret; pass `timescaledb.existingSecret` to manage it outside the chart.

## Test on a laptop

```bash
bash k8s/local/up.sh        # builds images, starts one k3s node in Docker, installs with values-local.yaml
#   http://localhost:8081/status
bash k8s/local/down.sh      # removes the node, its volume and the kubeconfig
```

The local profile has no cameras and no GPU, and leaves yolo out (its image is 26 GB); `anomaly_inference` stands in as the inference service. `helm` runs from the `alpine/helm` image, so only `docker` and `kubectl` are needed on the laptop.

Measured on a laptop (12 cores, 7.7 GB for Docker, k3s v1.31.5): `up.sh` takes about 3.5 minutes from nothing to four Running pods; the node uses about 1.6 GB RAM idle, of which MVE itself is about 180 MB. The CoreDNS aliases were resolving within a minute of the install, with no restart.

## Checks

```bash
helm lint k8s/mve -f k8s/mve/values-edge.yaml
helm upgrade --install mve k8s/mve -n mve -f k8s/mve/values-edge.yaml --dry-run=server   # validate against the API
```

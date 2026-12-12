#!/usr/bin/env bash
# Throwaway MVE test cluster on a laptop: one k3s node inside Docker, images imported from
# the local Docker daemon, chart installed with the values-local profile.
#
#   bash k8s/local/up.sh            # build images, start the node, install MVE
#   bash k8s/local/down.sh          # remove everything (container, volume, kubeconfig)
#
# Needs: docker, kubectl. helm runs from the alpine/helm image, so it is not installed.
# Works from Git Bash on Windows and from Linux.
set -euo pipefail
export MSYS_NO_PATHCONV=1   # keep container paths like /chart intact on Git Bash

# Paths handed to docker must be Windows style on Git Bash (pwd -W); plain pwd elsewhere.
winpath() { (cd "$1" && (pwd -W 2>/dev/null || pwd)); }

ROOT="$(winpath "$(dirname "$0")/../..")"
TAG="$(tr -d '[:space:]' < "$ROOT/VERSION")"
NODE=mve-k3s
K3S_IMAGE=rancher/k3s:v1.31.5-k3s1
HELM_IMAGE=alpine/helm:3.17.0
KCFG_DIR="${MVE_K8S_TOOLS:-$HOME/.mve-k8s}"
mkdir -p "$KCFG_DIR"
KCFG_DIR="$(winpath "$KCFG_DIR")"
WEB_PORT="${MVE_WEB_PORT:-8081}"

echo "== images (tag $TAG)"
docker build -q -t "monitait/mve:$TAG" "$ROOT/vision_engine"
docker build -q -t "anomaly_inference:$TAG" "$ROOT/anomaly_inference"

if ! docker ps --format '{{.Names}}' | grep -qx "$NODE"; then
  echo "== starting $NODE"
  docker volume create "$NODE-data" >/dev/null
  docker run -d --name "$NODE" --privileged --tmpfs /run --tmpfs /var/run \
    -p 6443:6443 -p "$WEB_PORT:80" -v "$NODE-data:/var/lib/rancher/k3s" \
    "$K3S_IMAGE" server --disable=traefik --tls-san=127.0.0.1 >/dev/null
fi
for _ in $(seq 1 60); do
  docker exec "$NODE" kubectl get nodes 2>/dev/null | grep -q ' Ready' && break
  sleep 3
done
docker exec "$NODE" cat /etc/rancher/k3s/k3s.yaml > "$KCFG_DIR/kubeconfig.yaml"
export KUBECONFIG="$KCFG_DIR/kubeconfig.yaml"
kubectl get nodes

echo "== importing images into the node"
for img in "monitait/mve:$TAG" "anomaly_inference:$TAG"; do
  docker save "$img" | docker exec -i "$NODE" ctr -n k8s.io images import - >/dev/null
done

echo "== helm install"
# helm runs in a container that shares the node's network namespace, so 127.0.0.1:6443 is the API.
docker run --rm --network "container:$NODE" \
  -v "$ROOT/k8s/mve:/chart:ro" -v "$KCFG_DIR/kubeconfig.yaml:/root/.kube/config:ro" \
  "$HELM_IMAGE" upgrade --install mve /chart -n mve --create-namespace \
  -f /chart/values-local.yaml --set image.tag="$TAG" --set inference.anomaly.tag="$TAG" --wait --timeout 10m

kubectl -n mve get pods
echo
echo "MVE status page: http://localhost:$WEB_PORT/status"
echo "kubectl: export KUBECONFIG=$KCFG_DIR/kubeconfig.yaml"

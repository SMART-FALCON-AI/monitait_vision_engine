#!/usr/bin/env bash
# Remove the throwaway test cluster started by up.sh. The locally built images stay
# (docker rmi monitait/mve:<tag> anomaly_inference:<tag> to drop them too).
set -uo pipefail
NODE=mve-k3s
KCFG_DIR="${MVE_K8S_TOOLS:-$HOME/.mve-k8s}"
docker rm -f "$NODE" 2>/dev/null && echo "removed container $NODE"
docker volume rm "$NODE-data" 2>/dev/null && echo "removed volume $NODE-data"
rm -f "$KCFG_DIR/kubeconfig.yaml" && echo "removed kubeconfig"

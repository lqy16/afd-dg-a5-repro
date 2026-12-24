#!/usr/bin/env bash
# Host-side entry point for an existing A5 image and an offline, same-path mount.
set -euo pipefail
cd "$(dirname "$0")"
root=$(pwd -P)
container=${CONTAINER:-afd-dg-a5-repro}
image=${IMAGE:-local/vllm-ascend:a5-v035-9191355f-20261216}
image_id=sha256:4477ba5bfe2e0aead362024a9ae2bfa23120fcea3513b5e932e04a8483e6fd90
model=${MODEL_PATH:-/mnt/xds/sfs/DeepSeek-V4.1-Flash-1017/v1}
trial=${TRIAL:-trial01}
action=${1:-help}
study=${2:-all}
case "$action" in
    create|check|build|run) ;;
    *) echo 'bash a5.sh create | {check,build,run} [all|e2e|op]'; exit 2 ;;
esac
case "$study" in
    all|e2e|op) ;;
    *) echo "Invalid study $study"; exit 2 ;;
esac
if [[ "$root" =~ [[:space:]:] ]]; then echo 'Choose a path without spaces or colons'; exit 2; fi
if [[ "$action" == create ]]; then
    [[ "$(docker image inspect -f '{{.Id}}' "$image")" == "$image_id" ]] || { echo 'Wrong image ID'; exit 1; }
    if docker container inspect "$container" >/dev/null 2>&1; then
        echo "Container exists. Use CONTAINER=$container bash a5.sh check $study"
        exit 1
    fi
    mounts=()
    for x in davinci_manager hisi_hdc ummu uburma infiniband davinci{0..7}; do
        [[ -e /dev/$x ]] || { echo "Missing /dev/$x"; exit 1; }
        mounts+=(--device "/dev/$x")
    done
    for p in /usr/local/Ascend/{driver,firmware} /etc/cloud/topo /etc/hccl_rootinfo.json /etc/hixlep /usr/lib64/{libhrn5-rdmav34.so,libibv_extend.so.4}; do
        [[ -e "$p" ]] || { echo "Missing $p"; exit 1; }
        mounts+=(-v "$p:$p:ro")
    done
    if [[ "$study" != op ]]; then
        [[ "$model" = /* && -d "$model" ]] || { echo "Missing MODEL_PATH=$model"; exit 1; }
        mounts+=(-v "$model:$model:ro")
    fi
    docker run -d --name "$container" --network host --privileged --runtime ascend --ipc host \
      --ulimit memlock=-1:-1 --ulimit core=0:0 "${mounts[@]}" \
      -v "$root:$root" -w "$root" \
      -v /usr/lib64/libibv_extend.so.4:/usr/lib64/libibv_extend.so:ro \
      -e IBV_EXTEND_DRIVERS=/usr/lib64/libhrn5-rdmav34.so \
      -e ASCEND_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 -e TZ=Asia/Shanghai \
      "$image" sleep infinity
fi
[[ "$(docker inspect -f '{{.Image}} {{.State.Running}}' "$container")" == "$image_id true" ]] || {
    echo "Check container name, image ID and running state for $container"; exit 1; }
opts=(exec -i --user 0:0 -e "TRIAL=$trial" -e "MODEL_PATH=$model" -e PYTHONDONTWRITEBYTECODE=1 -w "$root" "$container")
echo "Container $container, work $root, trial $trial, suite $study"
docker "${opts[@]}" test -s "$root/run.py"
if [[ "$action" == create || "$action" == check ]]; then
    docker "${opts[@]}" bash -s -- "$study" <<'CHECK'
set -eo pipefail
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/cann/share/info/ascendnpu-ir/bin/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1
for exe in python3 g++ readelf bisheng npu-smi; do command -v "$exe"; done
test -s /etc/hccl_rootinfo.json
getent passwd 0
npu-smi info
python3 -B prepare.py verify
python3 -B - "$1" <<'PY'
import json,os,sys
from pathlib import Path
from importlib.metadata import version
from importlib.util import find_spec
from run import check,check_model
c=json.loads(Path('/usr/share/vllm-ascend/build-info.json').read_text())['components']
for pkg,rev in [('vllm','4cc0dd4cb95e7cbe783e2532778520cfda95b914'),('vllm_ascend','9191355fcfe9d1c876b52c290932037c56ccbc44')]:
    check(c[pkg]['commit_sha']==rev,pkg)
check(Path(os.environ['ASCEND_HOME_PATH']).resolve().name=='cann-9.3.0.P253','CANN mismatch')
check('fd5d22d' in version('deep-gemm-ascend'),'DG mismatch')
for module in ('torch','torch_npu','deep_gemm','setuptools'):
    check(find_spec(module) is not None,module)
if sys.argv[1]!='op':
    check_model(Path(os.environ['MODEL_PATH']))
print('A5_ENV_OK')
PY
CHECK
    exit 0
fi
# Serialize this launcher's hardware runs across containers on this host.
if [[ "$action" == run ]]; then
    exec 9>/run/lock/afd-dg-a5-repro.lock
    flock -n 9 || { echo 'Another A5 reproduction run holds the host lock'; exit 1; }
fi
exec docker "${opts[@]}" python3 -u -B run.py "$action" "$study"

#!/usr/bin/env bash
# Hy4-Flash on RTX PRO 6000 (Blackwell): one-command serve launcher.
# Usage:
#   ./start.sh check              # preflight only
#   ./start.sh fetch-bin          # download prebuilt basalt from GitHub Release v1.0.0
#   ./start.sh fetch-pack         # sparse-download the public reference pack
#   ./start.sh c1                 # interactive, --spec 0
#   ./start.sh c1-spec            # interactive, --spec 3  (default)
#   ./start.sh c8                 # batch / eval, --spec 0
#   ./start.sh c1-spec --port 8080   # extra flags after the preset go to basalt serve
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_DIR="${MODEL_DIR:-$ROOT/model}"
ENGINE_DIR="${ENGINE_DIR:-$ROOT/engine}"
SHM_DIR="${SHM_DIR:-/dev/shm/hy4}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
SLOT_CTX="${SLOT_CTX:-73728}"
BIN_SHA="a687714e858a428794d38fa02e26c41461eacc32ab433575d1e2119dd4274f59"
PACK_NAME="Hy4-flash-NVFP4.basalt"
RELEASE_REPO="${RELEASE_REPO:-MerkyorLynn/hy4-flash-blackwell-deploy}"
RELEASE_TAG="${RELEASE_TAG:-v1.0.0}"
BIN_URL="${BASALT_URL:-https://github.com/${RELEASE_REPO}/releases/download/${RELEASE_TAG}/basalt}"
MIN_SHM_GIB="${MIN_SHM_GIB:-72}"
MIN_VRAM_MIB="${MIN_VRAM_MIB:-90000}"

log() { printf '%s %s\n' "$(date +%H:%M:%S)" "$*"; }
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

sha256_of() {
  sha256sum -b "$1" | awk '{print $1}'
}

cmd="${1:-c1-spec}"
shift || true

case "$cmd" in
  check|fetch-bin|fetch-pack|c1|c1-spec|c8) ;;
  -h|--help|help)
    sed -n '2,10p' "$0"
    exit 0
    ;;
  *)
    die "unknown command: $cmd  (try: check | fetch-bin | fetch-pack | c1 | c1-spec | c8)"
    ;;
esac

parallel=1
spec=3
case "$cmd" in
  c1)      parallel=1; spec=0 ;;
  c1-spec) parallel=1; spec=3 ;;
  c8)      parallel=8; spec=0 ;;
esac
max_context=$((parallel * SLOT_CTX))

detect_cuda() {
  local c
  for c in "${CUDA_HOME:-}" "${CUDA_PATH:-}" /usr/local/cuda-13.1 /usr/local/cuda /usr/local/cuda-13; do
    if [[ -n "$c" && ( -d "$c/lib" || -d "$c/lib64" ) ]]; then
      printf '%s' "$c"
      return 0
    fi
  done
  return 1
}

check_gpu() {
  command -v nvidia-smi >/dev/null 2>&1 || die "nvidia-smi not found"
  local name mem cap
  name="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1 | sed 's/[[:space:]]*$//')"
  mem="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n1 | tr -d ' ')"
  cap="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d ' ')"
  log "GPU: $name  VRAM=${mem} MiB  compute=${cap}"
  if [[ "${ALLOW_OTHER_GPU:-0}" != "1" ]]; then
    echo "$name" | grep -qiE 'PRO 6000|RTX 6000 Pro|Blackwell' \
      || die "expected an RTX PRO 6000 (Blackwell). Set ALLOW_OTHER_GPU=1 to override (unsupported)."
    if [[ "${cap%%.*}" != "12" ]]; then
      log "WARN: compute capability is $cap (verified build is sm_120 / 12.0)"
    fi
    [[ "$mem" -ge "$MIN_VRAM_MIB" ]] \
      || die "VRAM ${mem} MiB is below ${MIN_VRAM_MIB} MiB required for 72K x 8 slots"
  fi
}

shm_free_gib() {
  if [[ -d "$SHM_DIR" || -d /dev/shm ]]; then
    df -B1G --output=avail "${SHM_DIR:-/dev/shm}" 2>/dev/null | tail -n1 | tr -d ' ' \
      || df -B1G --output=avail /dev/shm | tail -n1 | tr -d ' '
  fi
}

check_shm() {
  mkdir -p "$SHM_DIR"
  local fstype
  fstype="$(df -T "$SHM_DIR" 2>/dev/null | awk 'NR==2{print $2}' || true)"
  if [[ "${ALLOW_SSD_ENGRAM:-0}" != "1" && "$fstype" != "tmpfs" && "$fstype" != "ramfs" ]]; then
    die "SHM_DIR ($SHM_DIR) is on '${fstype:-unknown}', NOT tmpfs/ramfs! Engram (~59 GiB) MUST live in RAM (/dev/shm), never on SSD (SSD mmap drops speed from ~91-296 to ~25-38 tok/s). Set SHM_DIR=/dev/shm/hy4 (or ALLOW_SSD_ENGRAM=1 to override)."
  fi
  local free
  free="$(shm_free_gib)"
  log "SHM_DIR=$SHM_DIR (fs=${fstype:-tmpfs}) avail: ${free} GiB  (need ~${MIN_SHM_GIB} GiB for Engram-resident pack)"
  if [[ "${SKIP_SHM_CHECK:-0}" != "1" && "${free:-0}" -lt "$MIN_SHM_GIB" ]]; then
    local pack="$SHM_DIR/$PACK_NAME"
    if [[ -f "$pack" ]]; then
      log "WARN: free shm ${free} GiB < ${MIN_SHM_GIB} GiB, but $pack already exists; continuing"
    else
      die "/dev/shm only has ${free} GiB free; Engram must be RAM-resident. Need ~${MIN_SHM_GIB} GiB (or set SKIP_SHM_CHECK=1)."
    fi
  fi
}

BIN="$ENGINE_DIR/bin/basalt"
FLAGS="$ENGINE_DIR/flags.sh"
fetch_bin() {
  command -v curl >/dev/null 2>&1 || die "curl is required to download the prebuilt binary"
  mkdir -p "$ENGINE_DIR/bin"
  local tmp="$BIN.partial"
  log "downloading $BIN_URL"
  curl -fL --retry 8 --retry-delay 3 -o "$tmp" "$BIN_URL" || die "failed to download $BIN_URL"
  local got
  got="$(sha256_of "$tmp")"
  [[ "$got" == "$BIN_SHA" ]] || { rm -f "$tmp"; die "downloaded binary SHA256 mismatch: $got (expected $BIN_SHA)"; }
  chmod +x "$tmp"
  mv -f "$tmp" "$BIN"
  log "wrote $BIN  SHA256 ok ($BIN_SHA)"
}

check_engine() {
  [[ -f "$ENGINE_DIR/serve/server.py" ]] || die "missing Python serve package at $ENGINE_DIR/serve/server.py"
  [[ -f "$ENGINE_DIR/tools/model_file.py" && -f "$ENGINE_DIR/tools/tokenizer.py" ]] \
    || die "missing engine/tools/{model_file,tokenizer}.py"
  [[ -f "$FLAGS" ]] || die "missing $FLAGS"
  if [[ ! -x "$BIN" ]]; then
    log "engine binary missing; fetching Release $RELEASE_TAG"
    fetch_bin
  fi
  local got
  got="$(sha256_of "$BIN")"
  [[ "$got" == "$BIN_SHA" ]] || die "binary SHA256 mismatch: $got (expected $BIN_SHA)"
  log "binary SHA256 ok ($BIN_SHA)"
}

MANIFEST="$MODEL_DIR/own-experts.manifest"
write_manifest() {
  local i f
  [[ -d "$MODEL_DIR/moe-experts" ]] || die "missing $MODEL_DIR/moe-experts"
  {
    echo 'HY4_NVFP4_EXPERT_LAYERS_V1'
    for i in $(seq 1 41); do
      f="$(printf '%s/moe-experts/layer-%02d.experts.nvfp4' "$MODEL_DIR" "$i")"
      [[ -f "$f" ]] || die "missing expert layer: $f"
      printf '%d "%s"\n' "$i" "$f"
    done
  } > "$MANIFEST"
  log "wrote $MANIFEST (41 layers, absolute paths)"
}

check_weights() {
  local missing=0
  [[ -f "$MODEL_DIR/fp8-trunk/trunk.fp8" ]] || { log "missing $MODEL_DIR/fp8-trunk/trunk.fp8"; missing=1; }
  [[ -f "$MODEL_DIR/fp8-trunk/trunk.tsv" ]] || { log "missing $MODEL_DIR/fp8-trunk/trunk.tsv"; missing=1; }
  if [[ "$missing" -eq 1 ]]; then
    die "model weights are not in $MODEL_DIR. Download this repo's fp8-trunk/ and moe-experts/ first (see README)."
  fi
}

PACK_JSON="$MODEL_DIR/reference-pack.json"
fetch_pack() {
  command -v python3 >/dev/null 2>&1 || die "python3 is required"
  command -v curl >/dev/null 2>&1 || die "curl is required"
  [[ -f "$PACK_JSON" ]] || die "missing $PACK_JSON"
  local dest="${PACK_DEST:-$MODEL_DIR/$PACK_NAME}"
  python3 - "$PACK_JSON" "$dest" <<'PY'
import hashlib, json, os, subprocess, sys, time
from pathlib import Path
meta, dest = Path(sys.argv[1]), Path(sys.argv[2])
ref = json.loads(meta.read_text())
hf_base = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
url = f"{hf_base}/{ref['repo']}/resolve/{ref['revision']}/{ref['filename']}"
total = int(ref["expected_bytes"])
ex = ref["sections"]["experts"]
e0, e1 = int(ex["offset"]), int(ex["offset"]) + int(ex["bytes"])
dest.parent.mkdir(parents=True, exist_ok=True)
if not dest.exists():
    with open(dest, "wb") as f:
        f.truncate(total)
done_path = dest.with_suffix(dest.suffix + ".ranges")
doneset = set(done_path.read_text().split()) if done_path.exists() else set()
chunk = 1 << 30
ranges = []
for a, b in ((0, e0), (e1, total)):
    x = a
    while x < b:
        ranges.append((x, min(b, x + chunk)))
        x += chunk
t0, got = time.time(), 0
for a, b in ranges:
    key = f"{a}-{b}"
    if key in doneset:
        got += b - a
        continue
    data = None
    for attempt in range(8):
        r = subprocess.run(
            ["curl", "-fsSL", "-L", "-r", f"{a}-{b-1}", url],
            capture_output=True,
        )
        if r.returncode == 0 and len(r.stdout) == b - a:
            data = r.stdout
            break
        print(f"retry {key} rc={r.returncode} n={len(r.stdout)}", flush=True)
        time.sleep(5)
    if data is None:
        sys.exit(f"range failed {key}")
    with open(dest, "r+b") as f:
        f.seek(a)
        f.write(data)
    with open(done_path, "a") as f:
        f.write(key + "\n")
    got += b - a
    dt = max(1, time.time() - t0)
    print(f"PACK {key} {got/1e9:.1f} GB  {got/1e6/dt:.0f} MB/s", flush=True)
bad = []
with open(dest, "rb") as f:
    for name, s in ref["sections"].items():
        if name == "experts":
            continue
        f.seek(int(s["offset"]))
        h, left = hashlib.sha256(), int(s["bytes"])
        while left:
            b = f.read(min(left, 1 << 24))
            if not b:
                break
            h.update(b)
            left -= len(b)
        if h.hexdigest() != s["sha256"]:
            bad.append(name)
if bad:
    sys.exit("section SHA mismatch: " + ", ".join(bad))
print("PACK_SECTIONS ALL_OK", dest)
PY
}

stage_pack() {
  local src="" shm="$SHM_DIR/$PACK_NAME"
  mkdir -p "$SHM_DIR"
  if [[ -f "$shm" ]]; then
    src="$shm"
  elif [[ -f "$MODEL_DIR/$PACK_NAME" ]]; then
    src="$MODEL_DIR/$PACK_NAME"
    if [[ "$src" != "$shm" ]]; then
      log "sparse-copy $src -> $shm (Engram must live in RAM, not SSD mmap)"
      cp --sparse=always "$src" "$shm"
    fi
  else
    die "reference pack not found at $MODEL_DIR/$PACK_NAME or $shm. Run: $0 fetch-pack"
  fi
  ln -sfn "$MODEL_DIR/fp8-trunk/trunk.fp8" "$SHM_DIR/${PACK_NAME}.trunk-fp8.bin"
  cp -f "$MODEL_DIR/fp8-trunk/trunk.tsv" "$SHM_DIR/${PACK_NAME}.trunk-fp8.tsv"
  PACK="$SHM_DIR/$PACK_NAME"
  log "pack ready: $PACK"
}

build_env_exports() {
  unset HY4_VERIFY_EXPERT_LOAD || true
  set -a
  # shellcheck source=/dev/null
  source "$FLAGS"
  set +a
  export HY4_EXPERT_LAYER_FILES="$MANIFEST"
  unset HY4_VERIFY_EXPERT_LOAD || true
  local cuda=""
  cuda="$(detect_cuda || true)"
  local libs=()
  [[ -n "$cuda" && -d "$cuda/lib" ]] && libs+=("$cuda/lib")
  [[ -n "$cuda" && -d "$cuda/lib64" ]] && libs+=("$cuda/lib64")
  [[ -d /usr/lib64-nvidia ]] && libs+=("/usr/lib64-nvidia")
  if [[ ${#libs[@]} -gt 0 ]]; then
    local joined
    joined="$(IFS=:; printf '%s' "${libs[*]}")"
    export LD_LIBRARY_PATH="${joined}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  fi
  export PYTHONPATH="$ENGINE_DIR/tools${PYTHONPATH:+:$PYTHONPATH}"
  if [[ -n "$cuda" ]]; then
    log "CUDA runtime: $cuda"
  else
    log "WARN: CUDA toolkit dir not found; relying on the system linker for libcudart/libcublas"
  fi
}

preflight() {
  check_engine
  if [[ "$cmd" != "fetch-pack" ]]; then
    check_gpu
    check_shm
    check_weights
    write_manifest
  fi
}

if [[ "$cmd" == "check" ]]; then
  preflight
  if [[ -f "$MODEL_DIR/$PACK_NAME" || -f "$SHM_DIR/$PACK_NAME" ]]; then
    log "reference pack present"
  else
    log "WARN: reference pack not staged yet (run ./start.sh fetch-pack)"
  fi
  log "preflight ok"
  exit 0
fi

if [[ "$cmd" == "fetch-bin" ]]; then
  fetch_bin
  exit 0
fi

if [[ "$cmd" == "fetch-pack" ]]; then
  check_engine
  fetch_pack
  exit 0
fi

preflight
stage_pack
build_env_exports

py="${PYTHON:-python3}"
command -v "$py" >/dev/null 2>&1 || die "python3 not found (set PYTHON=...)"

log "preset=$cmd  parallel=$parallel  spec=$spec  max-context=$max_context  kv=fp16  resident-budget=2GiB"
log "sampling for clients: temperature=1.0  reasoning_effort=max  (xhigh maps to max)"
log "listening http://${HOST}:${PORT}/v1"
log "cwd=$ENGINE_DIR  HY4_EXPERT_LAYER_FILES=$HY4_EXPERT_LAYER_FILES  HY4_VERIFY_EXPERT_LOAD is unset"

cd "$ENGINE_DIR"
exec "$BIN" serve "$PACK" \
  --python "$py" \
  --host "$HOST" \
  --port "$PORT" \
  --parallel "$parallel" \
  --max-context "$max_context" \
  --kv fp16 \
  --diag-rows 256 \
  --spec "$spec" \
  --vision off \
  --resident-budget-gib 2 \
  "$@"

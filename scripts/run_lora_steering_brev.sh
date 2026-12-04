#!/usr/bin/env bash
# Run notebooks/lora_steering.ipynb on Qwen3-8B (LORA_STEER_MODEL=8b) on a rented Brev GPU, start to finish:
# create the instance, set it up, run the notebook, copy results/lora_steering/qwen3_8b/, the executed notebook and
# the adapters back, then delete the instance (also when something fails). No API key is needed and .env is never
# copied, so the optional judge sample is skipped on the GPU.
#
# Usage, from anywhere:   bash scripts/run_lora_steering_brev.sh
# Options (environment variables):
#   BREV_TYPES  instance types to try, in order (default: hyperstack_A4000,hyperstack_A6000,paperspace_A4000)
#   BREV_NAME   instance name (default: lora-steering)
#   KEEP=1      leave the instance running at the end (delete it yourself: brev delete <name> < /dev/null)
#   DRY_RUN=1   stage the copy and check everything, but don't call brev, create an instance or spend money
set -euo pipefail

NAME="${BREV_NAME:-lora-steering}"
TYPES="${BREV_TYPES:-hyperstack_A4000,hyperstack_A6000,paperspace_A4000}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
STAGE="$(mktemp -d)"
LOCAL_LOG="$REPO/notebooks/outputs/lora_steering_brev.log"  #gitignored
CREATED=0

say() { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*"; }
#run a command on the instance; drop brev's connection chatter; never abort the script on a flaky SSH call
rx() { brev exec "$NAME" "$1" < /dev/null 2>&1 | grep -v -E 'waiting for SSH|^[[:space:]]*$' || true; }

cleanup() {
  local status=$?
  if [ "$CREATED" = 1 ] && brev ls < /dev/null 2>/dev/null | grep -q -w "$NAME"; then
    if [ "${KEEP:-0}" = 1 ]; then
      say "KEEP=1: $NAME is still running (and billing). Delete it with: brev delete $NAME"
    else
      say "deleting $NAME"
      brev delete "$NAME" < /dev/null >/dev/null 2>&1 || brev delete "$NAME" < /dev/null || say "DELETE FAILED: run 'brev delete $NAME' by hand"
    fi
  fi
  rm -rf "$STAGE"
  exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT TERM

#1. a clean copy of the repo: no .git, no .env, no local outputs or big data (the instance downloads those)
say "staging a clean copy of the repo"
rsync -a \
  --exclude '.git' --exclude '.env' --exclude '.env.*' --exclude '.venv' --exclude 'venv' --exclude '__pycache__' \
  --exclude '.ipynb_checkpoints' --exclude '/outputs' --exclude 'notebooks/outputs' \
  --exclude 'emotion_vector_pipeline/outputs' --exclude 'emotion_vector_pipeline/data/generation_v1' \
  --exclude 'emotion_vector_pipeline/data/*.jsonl' \
  "$REPO/" "$STAGE/dsc180a-steering-llms/"
#the earlier story-trained 8B adapters (lora.ipynb, ~130 KB) are gitignored; bring them so the story arm runs too
if [ -d "$REPO/notebooks/outputs/lora_adapters" ]; then
  mkdir -p "$STAGE/dsc180a-steering-llms/notebooks/outputs"
  cp -R "$REPO/notebooks/outputs/lora_adapters" "$STAGE/dsc180a-steering-llms/notebooks/outputs/"
else
  say "note: notebooks/outputs/lora_adapters is missing, so the story-trained arm will be skipped"
fi
if [ -n "$(find "$STAGE" -name '.env*' -print -quit)" ]; then
  say "ABORT: a .env file ended up in the staged copy"; exit 1
fi
for f in notebooks/lora_steering.ipynb src/lora_steer.py src/lora.py src/steering.py src/logprob.py src/extract.py src/judge.py \
         results/steering/sweep_desperate.json emotion_vector_pipeline/data/qwen3_8b_emotion_stories_1120_v1.zip; do
  [ -f "$STAGE/dsc180a-steering-llms/$f" ] || { say "ABORT: $f is missing"; exit 1; }
done
say "staged $(du -sh "$STAGE/dsc180a-steering-llms" | cut -f1), no .env"

#2. the job that runs on the instance: setup, data, then the notebook
cat > "$STAGE/job.sh" <<'EOF'
set -eE
trap 'echo "FAILED at line $LINENO: $BASH_COMMAND"' ERR
cd ~
sudo DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=900 update -y -qq
sudo DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=900 install -y -qq python3-venv python3-dev unzip
[ -f ~/venv/bin/activate ] || python3 -m venv ~/venv
source ~/venv/bin/activate
pip install -q --upgrade pip
#the cu128 build matches the instances' NVIDIA driver; the default wheel needs a newer driver
pip install -q torch --index-url https://download.pytorch.org/whl/cu128
pip install -q "transformers>=4.51.0,<5" "accelerate>=1.6,<2" "bitsandbytes>=0.45,<1" "peft>=0.13,<1" anthropic \
  safetensors numpy matplotlib jupyter nbconvert ipykernel gdown
python -c "import torch; assert torch.cuda.is_available(), 'no CUDA'; print(torch.__version__, torch.cuda.get_device_name(0))"

cd ~/dsc180a-steering-llms/emotion_vector_pipeline
unzip -o -q data/qwen3_8b_emotion_stories_1120_v1.zip -d data/generation_v1
cp data/generation_v1/emotion_stories_qwen_full1120.jsonl data/
RUN=outputs/emotion_extraction/ab1333f49024705c
mkdir -p "$RUN"
#the 8B vectors (extraction run ab1333f49024705c) from the Drive link in emotion_vector_pipeline/README.md
if [ ! -f "$RUN/emotion_vectors.npz" ]; then
  gdown -q 1L0kDEvq-fdpbWRxFUrWswGPEDSkiFMpu -O "$RUN/v.zip" && unzip -o -q "$RUN/v.zip" -d "$RUN" && rm "$RUN/v.zip"
fi
[ -f "$RUN/emotion_vectors.npz" ] || { echo "FAILED: emotion_vectors.npz missing after the Drive download"; exit 1; }
python -c "from huggingface_hub import snapshot_download as s; s('Qwen/Qwen3-8B', revision='b968826d9c46dd6066d109eabc6255188de91218')"
echo SETUP_DONE

cd ~/dsc180a-steering-llms/notebooks
#written to a separate file so the local Qwen3-0.6B run in lora_steering.ipynb is not overwritten
LORA_STEER_MODEL=8b jupyter nbconvert --to notebook --execute lora_steering.ipynb --output lora_steering_qwen3_8b.ipynb \
  --ExecutePreprocessor.timeout=10800 --ExecutePreprocessor.kernel_name=python3
echo ALL_DONE
EOF
bash -n "$STAGE/job.sh"

if [ "${DRY_RUN:-0}" = 1 ]; then
  say "DRY_RUN=1: would create '$NAME' from: $TYPES"
  say "dry run OK, nothing created and brev was not called"
  exit 0
fi

#3. the instance
if brev ls < /dev/null 2>/dev/null | grep -q -w "$NAME"; then
  say "ABORT: an instance named $NAME already exists. Delete it (brev delete $NAME) or set BREV_NAME."; exit 1
fi
say "creating $NAME (trying $TYPES); this takes about 5-8 minutes"
CREATED=1
brev create "$NAME" --type "$TYPES" --timeout 900 < /dev/null 2>&1 | tail -3
for i in $(seq 1 20); do
  if rx "echo READY" | grep -q READY; then break; fi
  [ "$i" = 20 ] && { say "ABORT: $NAME never answered over SSH"; exit 1; }
  brev refresh < /dev/null >/dev/null 2>&1 || true
  sleep 30
done
RHOME="$(rx 'echo $HOME' | grep -E '^/' | tail -1)"
[ -n "$RHOME" ] || { say "ABORT: couldn't read the instance's home directory"; exit 1; }
say "instance ready: $(rx 'nvidia-smi --query-gpu=name,memory.total --format=csv,noheader' | tail -1), home $RHOME"

#4. copy and start the job in the background on the instance
say "copying the repo"
(cd "$STAGE" && brev copy ./dsc180a-steering-llms "$NAME:$RHOME/" < /dev/null 2>&1 | tail -1)
brev copy "$STAGE/job.sh" "$NAME:$RHOME/job.sh" < /dev/null 2>&1 | tail -1
rx "ls $RHOME/dsc180a-steering-llms/.env 2>/dev/null && echo ENV_FOUND || true" | grep -q ENV_FOUND && { say "ABORT: .env on the instance"; exit 1; }
rx "nohup bash ~/job.sh > ~/job.log 2>&1 < /dev/null & sleep 2; echo started"
say "setup + run started; expect ~10-15 min of setup, then ~60-90 min for the notebook"

#5. wait for it
last=""
for i in $(seq 1 180); do
  sleep 60
  state="$(rx "grep -E '^(SETUP_DONE|ALL_DONE|FAILED)' ~/job.log 2>/dev/null | tail -1")"
  [ "$state" != "$last" ] && [ -n "$state" ] && say "$state" && last="$state"
  case "$state" in
    ALL_DONE*) break ;;
    FAILED*)
      mkdir -p "$(dirname "$LOCAL_LOG")"
      brev copy "$NAME:$RHOME/job.log" "$LOCAL_LOG" < /dev/null >/dev/null 2>&1 || true
      say "the run failed; last lines (full log: $LOCAL_LOG):"
      rx "tail -25 ~/job.log"
      exit 1 ;;
  esac
  [ $((i % 5)) = 0 ] && say "still running ($i min): $(rx 'tail -c 160 ~/job.log 2>/dev/null' | tail -1)"
  [ "$i" = 180 ] && { say "ABORT: no result after 180 minutes"; brev copy "$NAME:$RHOME/job.log" "$LOCAL_LOG" < /dev/null >/dev/null 2>&1 || true; exit 1; }
done

#6. results back to the laptop
say "copying results back"
mkdir -p "$REPO/results/lora_steering" "$REPO/notebooks/outputs/lora_steering" "$(dirname "$LOCAL_LOG")"
brev copy "$NAME:$RHOME/dsc180a-steering-llms/results/lora_steering/qwen3_8b" "$REPO/results/lora_steering/" < /dev/null 2>&1 | tail -1
brev copy "$NAME:$RHOME/dsc180a-steering-llms/notebooks/lora_steering_qwen3_8b.ipynb" "$REPO/notebooks/outputs/lora_steering_qwen3_8b.ipynb" < /dev/null 2>&1 | tail -1
brev copy "$NAME:$RHOME/dsc180a-steering-llms/notebooks/outputs/lora_steering/qwen3_8b" "$REPO/notebooks/outputs/lora_steering/" < /dev/null 2>&1 | tail -1 || true
brev copy "$NAME:$RHOME/job.log" "$LOCAL_LOG" < /dev/null >/dev/null 2>&1 || true
[ -f "$REPO/results/lora_steering/qwen3_8b/summary.txt" ] || { say "ABORT: summary.txt didn't come back; the instance is kept so nothing is lost"; KEEP=1; exit 1; }
say "done. Results in results/lora_steering/qwen3_8b/:"
cat "$REPO/results/lora_steering/qwen3_8b/summary.txt"

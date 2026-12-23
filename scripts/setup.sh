#!/usr/bin/env bash
# 安装录音转写要用的环境：Python 依赖（mlx-whisper、sherpa-onnx）和两个说话人分离模型。
# 装到 $MEETING_MINUTES_HOME（默认 ~/.local/share/meeting-minutes）。已经装好的部分会跳过，可以重复跑。
# 转写模型（whisper-large-v3-turbo，约 1.5 GB）不在这里下，第一次转写时由 mlx-whisper 自动下载。
set -euo pipefail

BASE="${MEETING_MINUTES_HOME:-$HOME/.local/share/meeting-minutes}"
VENV="$BASE/venv"
SEG_DIR="$BASE/models/segmentation"
EMB_DIR="$BASE/models/embedding"
SEG_NAME="sherpa-onnx-pyannote-segmentation-3-0"
EMB_NAME="3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx"
RELEASES="https://github.com/k2-fsa/sherpa-onnx/releases/download"
SEG_URL="$RELEASES/speaker-segmentation-models/$SEG_NAME.tar.bz2"
# 下面的 recongition 是上游发布页的原拼写，不要改
EMB_URL="$RELEASES/speaker-recongition-models/$EMB_NAME"

if [ "$(uname -s)" != "Darwin" ] || [ "$(uname -m)" != "arm64" ]; then
  echo "只支持 Apple Silicon 的 Mac（mlx-whisper 依赖 MLX）。" >&2
  exit 1
fi

if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "提醒：PATH 里没有 ffmpeg，转写前要先装好（brew install ffmpeg）。" >&2
fi

mkdir -p "$BASE" "$SEG_DIR" "$EMB_DIR"

echo "1/3 Python 环境：$VENV"
if command -v uv >/dev/null 2>&1; then
  [ -x "$VENV/bin/python" ] || uv venv --python 3.12 "$VENV"
  uv pip install --python "$VENV/bin/python" mlx-whisper sherpa-onnx numpy scipy
else
  if ! python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
    echo "需要 Python 3.10 以上。装 uv（https://docs.astral.sh/uv/）后重跑，它会自己准备 Python。" >&2
    exit 1
  fi
  [ -x "$VENV/bin/python" ] || python3 -m venv "$VENV"
  "$VENV/bin/python" -m pip install --upgrade pip
  "$VENV/bin/python" -m pip install mlx-whisper sherpa-onnx numpy scipy
fi

echo "2/3 分段模型（pyannote segmentation 3.0，约 7 MB）"
if [ -f "$SEG_DIR/$SEG_NAME/model.onnx" ]; then
  echo "  已有，跳过"
else
  tmp="$(mktemp -d)"
  curl -fL --retry 3 -o "$tmp/seg.tar.bz2" "$SEG_URL"
  tar -xjf "$tmp/seg.tar.bz2" -C "$SEG_DIR"
  rm -rf "$tmp"
fi

echo "3/3 声纹模型（3D-Speaker ERes2Net 中文，约 38 MB）"
if [ -f "$EMB_DIR/$EMB_NAME" ]; then
  echo "  已有，跳过"
else
  curl -fL --retry 3 -o "$EMB_DIR/$EMB_NAME.part" "$EMB_URL"
  mv "$EMB_DIR/$EMB_NAME.part" "$EMB_DIR/$EMB_NAME"
fi

echo
MEETING_MINUTES_HOME="$BASE" "$VENV/bin/python" "$(cd "$(dirname "$0")" && pwd)/transcribe.py" check

#!/usr/bin/env python3
"""会议录音 → 带时间和发言人的文字记录。转写和说话人分离都在本机跑，录音不上传。

三个子命令：
  check   检查本机依赖和模型是否齐全，缺什么说什么。
  run     录音 → 转写（mlx-whisper）→ 说话人分离（sherpa-onnx）→ 按发言人合并成段，
          打印每个发言人的时长和几句长发言，供人把编号对到姓名。
  render  按 --map 给的姓名写出文字记录 md。

依赖和模型装在 $MEETING_MINUTES_HOME（默认 ~/.local/share/meeting-minutes），用 scripts/setup.sh 安装。
用哪个 python3 跑都行：当前解释器缺依赖时，会自动换成该目录下 venv 的解释器。
中间结果都放在 --workdir，已有的步骤不重跑（加 --force 重跑）。
"""
import argparse
import collections
import importlib.util
import json
import os
import platform
import re
import shutil
import subprocess
import sys

BASE = os.path.expanduser(os.environ.get("MEETING_MINUTES_HOME") or "~/.local/share/meeting-minutes")
VENV_PY = os.path.join(BASE, "venv", "bin", "python")
MODELS = os.path.join(BASE, "models")
SEG_MODEL = os.path.join(MODELS, "segmentation", "sherpa-onnx-pyannote-segmentation-3-0", "model.onnx")
EMB_MODEL = os.path.join(MODELS, "embedding", "3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx")
WHISPER_MODEL = os.environ.get("MEETING_MINUTES_WHISPER_MODEL") or "mlx-community/whisper-large-v3-turbo"
DEPS = ("mlx_whisper", "sherpa_onnx", "numpy", "scipy")
SETUP_HINT = "先跑技能目录下的 scripts/setup.sh 安装（装之前要征得用户同意）。"
REEXEC_FLAG = "MEETING_MINUTES_REEXEC"


def missing_deps():
    return [m for m in DEPS if importlib.util.find_spec(m) is None]


def use_venv():
    """当前解释器缺依赖时换成 venv 的解释器重跑；venv 也不行就退出并提示安装。"""
    lack = missing_deps()
    if not lack:
        return
    if os.path.exists(VENV_PY) and not os.environ.get(REEXEC_FLAG):
        os.environ[REEXEC_FLAG] = "1"
        os.execv(VENV_PY, [VENV_PY, os.path.abspath(__file__), *sys.argv[1:]])
    sys.exit(f"缺 Python 依赖：{'、'.join(lack)}。{SETUP_HINT}")


def mmss(sec):
    sec = int(sec)
    return f"{sec // 60:02d}:{sec % 60:02d}"


def step_wav(audio, workdir, force):
    wav = os.path.join(workdir, "asr.wav")
    if os.path.exists(wav) and not force:
        return wav
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        sys.exit("找不到 ffmpeg。装法：brew install ffmpeg，或把 ffmpeg 可执行文件放进 PATH。")
    if not os.path.exists(audio):
        sys.exit(f"找不到录音文件：{audio}")
    subprocess.run([ffmpeg, "-v", "error", "-y", "-i", audio, "-ar", "16000", "-ac", "1", wav], check=True)
    return wav


def step_asr(wav, workdir, language, force):
    out = os.path.join(workdir, "asr.json")
    if os.path.exists(out) and not force:
        return out
    if os.path.exists(out):
        os.remove(out)
    log = os.path.join(workdir, "asr.log")
    # 这三个防重复参数不能省：不带时，长录音会大段输出重复的短句
    cmd = [sys.executable, "-m", "mlx_whisper.cli", wav, "--model", WHISPER_MODEL, "--language", language,
           "--condition-on-previous-text", "False", "--word-timestamps", "True",
           "--hallucination-silence-threshold", "2",
           "--output-dir", workdir, "--output-format", "json", "--verbose", "False"]
    with open(log, "w") as f:
        code = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
    # mlx_whisper 出错时只打印一行、照样返回 0，所以要看结果文件在不在
    if code != 0 or not os.path.exists(out):
        sys.exit(f"转写失败，日志在 {log}。第一次跑要从 Hugging Face 下载模型 {WHISPER_MODEL}（约 1.5 GB），"
                 "先确认网络能访问。")
    return out


def step_diar(wav, workdir, speakers, force):
    out = os.path.join(workdir, f"diar_{speakers}.json")
    if os.path.exists(out) and not force:
        return out
    import numpy as np
    import scipy.io.wavfile as wavfile
    import sherpa_onnx
    for p in (SEG_MODEL, EMB_MODEL):
        if not os.path.exists(p):
            sys.exit(f"缺模型文件：{p}。{SETUP_HINT}")
    sr, x = wavfile.read(wav)
    audio = x.astype(np.float32) / 32768
    if audio.ndim > 1:
        audio = audio.mean(1)
    cfg = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(model=SEG_MODEL),
            num_threads=4),
        embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=EMB_MODEL, num_threads=4),
        clustering=sherpa_onnx.FastClusteringConfig(num_clusters=speakers, threshold=0.5),
        min_duration_on=0.3, min_duration_off=0.5)
    if not cfg.validate():
        sys.exit("说话人分离配置无效")
    result = sherpa_onnx.OfflineSpeakerDiarization(cfg).process(audio).sort_by_start_time()
    with open(out, "w") as f:
        json.dump([[s.start, s.end, s.speaker] for s in result], f)
    return out


def speaker_at(diar, start, end):
    """和 [start, end] 重叠最多的发言人；没有重叠时取 1 秒内最近的一段。"""
    best = collections.Counter()
    for a, z, p in diar:
        o = min(end, z) - max(start, a)
        if o > 0:
            best[p] += o
    if best:
        return best.most_common(1)[0][0]
    mid = (start + end) / 2
    near = min(diar, key=lambda d: min(abs(d[0] - mid), abs(d[1] - mid)), default=None)
    if near and min(abs(near[0] - mid), abs(near[1] - mid)) <= 1.0:
        return near[2]
    return -1


def split_segment(seg, diar):
    """一句转写里换了人就按词切开；不到 0.8 秒的碎片并回这一句的主发言人。"""
    words = [w for w in seg.get("words") or [] if w.get("word", "").strip()]
    whole = speaker_at(diar, seg["start"], seg["end"])
    if len(words) < 2:
        return [(seg["start"], whole, seg["text"].strip())]
    runs = []
    for w in words:
        p = speaker_at(diar, w["start"], w["end"])
        if runs and runs[-1][1] == p:
            runs[-1][2].append(w)
        else:
            runs.append([w["start"], p, [w]])
    kept = []
    for start, p, ws in runs:
        if p == -1 or ws[-1]["end"] - ws[0]["start"] < 0.8:
            p = whole
        if kept and kept[-1][1] == p:
            kept[-1][2].extend(ws)
        else:
            kept.append([start, p, list(ws)])
    return [(start, p, "".join(w["word"] for w in ws).strip()) for start, p, ws in kept]


def step_turns(asr_json, diar_json, workdir):
    with open(asr_json) as f:
        segs = json.load(f)["segments"]
    with open(diar_json) as f:
        diar = json.load(f)
    turns = []
    for seg in segs:
        if not seg["text"].strip():
            continue
        for start, p, text in split_segment(seg, diar):
            if not text:
                continue
            if turns and turns[-1]["speaker"] == p:
                turns[-1]["text"] += " " + text
            else:
                turns.append({"start": start, "speaker": p, "text": text})
    out = os.path.join(workdir, "turns.json")
    with open(out, "w") as f:
        json.dump({"turns": turns, "duration": segs[-1]["end"] if segs else 0}, f, ensure_ascii=False)
    return out, turns, diar


def cmd_check(a):
    ok = True

    def line(good, name, detail):
        nonlocal ok
        ok = ok and good
        print(f"[{'有' if good else '缺'}] {name}：{detail}")

    apple = sys.platform == "darwin" and platform.machine() == "arm64"
    line(apple, "系统", f"{platform.system()} {platform.machine()}" + ("" if apple else "（mlx-whisper 只支持 Apple Silicon 的 Mac）"))
    ffmpeg = shutil.which("ffmpeg")
    line(bool(ffmpeg), "ffmpeg", ffmpeg or "不在 PATH 里；brew install ffmpeg")
    lack = missing_deps()
    py = sys.executable
    if lack and os.path.exists(VENV_PY):
        probe = "import importlib.util as u; print(','.join(m for m in %r if u.find_spec(m) is None))" % (DEPS,)
        r = subprocess.run([VENV_PY, "-c", probe], capture_output=True, text=True)
        lack = [m for m in r.stdout.strip().split(",") if m] if r.returncode == 0 else list(DEPS)
        py = VENV_PY
    line(not lack, "Python 依赖", f"{py}" + (f"，缺 {'、'.join(lack)}" if lack else ""))
    line(os.path.exists(SEG_MODEL), "分段模型", SEG_MODEL)
    line(os.path.exists(EMB_MODEL), "声纹模型", EMB_MODEL)
    print(f"[--] 转写模型：{WHISPER_MODEL}，第一次转写时自动从 Hugging Face 下载（约 1.5 GB）")
    if not ok:
        sys.exit(f"\n环境不完整。{SETUP_HINT}")
    print("\n环境齐全。")


def cmd_run(a):
    use_venv()
    os.makedirs(a.workdir, exist_ok=True)
    wav = step_wav(a.audio, a.workdir, a.force)
    print("1/3 转写中（M 系列芯片上，45 分钟录音约 5 分钟；第一次还要下载模型）…", flush=True)
    asr = step_asr(wav, a.workdir, a.language, a.force)
    print("2/3 说话人分离中（45 分钟录音约 4 分钟，约 1.5 GB 内存）…", flush=True)
    diar_json = step_diar(wav, a.workdir, a.speakers, a.force)
    out, turns, diar = step_turns(asr, diar_json, a.workdir)
    total = collections.Counter()
    for s, e, p in diar:
        total[p] += e - s
    print(f"3/3 完成：{len(turns)} 段，写到 {out}\n")
    print("把下面的编号对到姓名，再跑 render --map 编号=姓名：")
    for p, sec in sorted(total.items(), key=lambda kv: -kv[1]):
        mine = sorted((t for t in turns if t["speaker"] == p), key=lambda t: -len(t["text"]))[:4]
        print(f"\n发言人 {p}：约 {int(sec) // 60} 分 {int(sec) % 60} 秒")
        for t in sorted(mine, key=lambda t: t["start"]):
            print(f"  {mmss(t['start'])} {t['text'][:70]}")


def cmd_render(a):
    path = os.path.join(a.workdir, "turns.json")
    if not os.path.exists(path):
        sys.exit(f"找不到 {path}，先跑 run。")
    with open(path) as f:
        data = json.load(f)
    names = {}
    for item in a.map or []:
        k, sep, v = item.partition("=")
        if not sep or not k.strip().lstrip("-").isdigit() or not v.strip():
            sys.exit(f"--map 要写成 编号=姓名，收到的是：{item}")
        names[int(k)] = v.strip()

    def name(p):
        return names.get(p) or ("未标" if p == -1 else f"发言人{p}")

    lines = [f"# {a.title}｜完整文字记录", ""]
    if a.meta:
        lines += [a.meta, ""]
    lines += [
        "发言人说明：由本机 mlx-whisper 转写、sherpa-onnx 自动区分发言人，再由整理人把编号对到姓名。"
        "自动区分会有错，短句和抢话处尤其容易标错；保留原始转写，不修正口误，同音错字较多。"
        "同一发言人连续的话合并成一段，段首时间是这段的起始时间。", ""]
    block = -1
    for t in data["turns"]:
        b = int(t["start"]) // 300
        if b != block:
            block = b
            lines += [f"## {b * 5:02d}:00", ""]
        lines += [f"**{name(t['speaker'])} {mmss(t['start'])}**　{t['text']}", ""]
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).rstrip() + "\n"
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        f.write(text)
    used = collections.Counter(name(t["speaker"]) for t in data["turns"])
    print(f"写到 {a.out}：{len(data['turns'])} 段；" + "，".join(f"{k} {v} 段" for k, v in used.most_common()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="检查依赖和模型")
    c.set_defaults(func=cmd_check)
    r = sub.add_parser("run", help="转写并区分发言人")
    r.add_argument("audio", help="录音文件（m4a、mp3、wav 等 ffmpeg 能读的格式）")
    r.add_argument("--workdir", required=True, help="中间结果目录，放临时目录")
    r.add_argument("--speakers", type=int, required=True, help="到场发言的人数；先问用户参会人")
    r.add_argument("--language", default="zh", help="录音语言，默认 zh")
    r.add_argument("--force", action="store_true", help="已有的中间结果也重跑")
    r.set_defaults(func=cmd_run)
    d = sub.add_parser("render", help="写出文字记录 md")
    d.add_argument("--workdir", required=True)
    d.add_argument("--out", required=True, help="输出的 md 路径")
    d.add_argument("--title", required=True, help="会议名，如「产品周会」")
    d.add_argument("--meta", help="文件头一行：日期、地点、录音时长、来源")
    d.add_argument("--map", action="append", help="编号=姓名，可重复，如 --map 0=张三 --map 1=李四")
    d.set_defaults(func=cmd_render)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()

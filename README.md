# meeting-minutes：录音直接出会议纪要

一个给 AI 助手用的技能（Skill），适用于 Claude Code、Codex、WorkBuddy、CodeBuddy 等支持 `SKILL.md` 技能格式的工具。给它一段会议录音，它在你的 Mac 上把录音转成文字、分出每个发言人，再写出一份先讲结论和待办的会议纪要。

不需要付费的转写或会议纪要服务：转写用 [mlx-whisper](https://github.com/ml-explore/mlx-examples/tree/main/whisper)，区分发言人用 [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)，都是开源的，都在本机运行。

## 它做什么

1. 问你到场发言的有几个人、各是谁。
2. 转写录音，自动区分发言人，列出每个编号说得最长的几句话。
3. 把编号对到姓名，请你确认。
4. 写出 `01-完整文字记录.md`，每段是「发言人 起始时间 内容」，按 5 分钟分节。
5. 写出 `02-会议纪要.md`：三行以内的结论、按人分的待办、按轻重分的要求，其余细节压成一行一条。
6. 列出需要你核对的地方（推断的负责人、听不清的数字、没分清发言人的句子），按你的答复修订。

文字记录长这样：

```
## 00:00

**张三 00:03**　我们先过一下上周的进度，接口联调这块现在卡在哪里

**李四 00:11**　卡在测试环境的账号，申请周一提了，还没批下来
```

## 运行条件

- Apple Silicon 的 Mac（M1 及以后）。mlx-whisper 依赖苹果的 MLX 框架，Intel Mac、Windows、Linux 用不了。
- [ffmpeg](https://ffmpeg.org/)：`brew install ffmpeg`。
- 磁盘约 3 GB：Python 依赖约 1.2 GB，转写模型约 1.5 GB，两个说话人分离模型约 45 MB。
- 建议装 [uv](https://docs.astral.sh/uv/)，安装脚本会用它准备 Python 3.12；没有 uv 时需要本机有 Python 3.10 以上。
- 一个支持技能、能在本机执行命令的 AI 工具，见下面的安装表。只能在网页里聊天的 AI 用不了，因为转写要在你的电脑上跑脚本。

## 安装

把仓库克隆到你所用工具的技能目录，目录名用 `meeting-minutes`：

| 工具 | 技能目录 |
|---|---|
| Claude Code | `~/.claude/skills/` |
| Codex | `~/.codex/skills/` |
| WorkBuddy | `~/.workbuddy/skills/` |
| CodeBuddy | `~/.codebuddy/skills/` |

以 Claude Code 为例，其他工具把路径换成表里对应的目录：

```bash
git clone https://github.com/XueJune/meeting-minutes-skill.git ~/.claude/skills/meeting-minutes
```

同时用几个工具时，克隆一份，在其余工具的技能目录里建软链即可，例如：

```bash
ln -s ~/.claude/skills/meeting-minutes ~/.codex/skills/meeting-minutes
```

表里没有的工具，只要它支持 `SKILL.md` 格式的技能，放进它的技能目录就行。各工具的技能目录以它自己的文档为准。

然后装转写环境（也可以不管，第一次使用时技能会检查环境，征得你同意后再装）。环境装一次，几个工具共用：

```bash
bash ~/.claude/skills/meeting-minutes/scripts/setup.sh
```

依赖和模型装在 `~/.local/share/meeting-minutes/`。想装到别处，安装和使用时都设环境变量 `MEETING_MINUTES_HOME`。转写模型在第一次转写时自动从 Hugging Face 下载；访问不了时，把环境变量 `HF_ENDPOINT` 指向你能访问的镜像。

## 使用

在 AI 工具里直接说「把这个录音整理成会议纪要」并给出文件路径。已经有文字记录时也可以把文字记录给它，只做纪要这一步。

支持斜杠命令的工具（如 Claude Code）也可以这样调用：

```
/meeting-minutes ~/Downloads/周会录音.m4a
```

脚本也能单独用，不经过 AI：

```bash
python3 scripts/transcribe.py check
```

```bash
python3 scripts/transcribe.py run 周会录音.m4a --workdir /tmp/asr --speakers 3
```

```bash
python3 scripts/transcribe.py render --workdir /tmp/asr --out 文字记录.md --title "产品周会" --map 0=张三 --map 1=李四 --map 2=王五
```

45 分钟的录音在 M 系列芯片的笔记本上大约要 10 分钟，峰值内存约 1.5 GB。

## 需要知道的限制

- **发言人人数要你给。** 不给人数时自动聚类会把一场会拆成很多个发言人，所以 `--speakers` 是必填项。
- **自动区分会有错。** 短句、抢话、声音相近的人容易标错。分错得多时换一个人数重跑，转写结果会复用，只重跑分离。
- **同音错字较多。** 人名、产品名、行话经常被转成同音字。文字记录保留原样，纪要里按上下文理解并列出对照。
- **纪要质量随模型而变。** 文字记录由脚本生成，用哪个工具结果都一样；纪要由 AI 按模板写，模型不同，遵守模板规则的程度会有差别。这套流程最初是在 Claude Code 里用出来的；其他工具按相同的技能格式安装，效果以实际使用为准。
- **针对中文调过。** 声纹模型是中文语料训练的，别的语言能转写（`--language en`），但发言人区分效果可能变差。
- **隐私。** 转写和说话人分离在本机完成，录音文件不上传。写纪要这一步由你使用的 AI 工具完成，文字记录会作为对话内容交给它背后的模型，敏感会议请按你所在组织的规定处理。

## 文件

```
SKILL.md                    技能说明，AI 按它执行
scripts/transcribe.py       转写、区分发言人、写出文字记录
scripts/setup.sh            安装依赖和模型
templates/会议纪要模板.md    纪要的结构、红线规则和版式规则
```

纪要的写法可以改：直接编辑 `templates/会议纪要模板.md`。

## 用到的开源项目

- [mlx-whisper](https://github.com/ml-explore/mlx-examples/tree/main/whisper)，转写模型 [whisper-large-v3-turbo](https://huggingface.co/mlx-community/whisper-large-v3-turbo)
- [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)，以及它发布的 [pyannote segmentation 3.0](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-segmentation-models) 和 [3D-Speaker ERes2Net](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models) 模型
- [ffmpeg](https://ffmpeg.org/)

各模型和依赖按它们自己的许可证使用。

## 许可证

本仓库的脚本和文档用 [MIT](LICENSE) 许可证。

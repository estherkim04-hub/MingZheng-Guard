# Guard 0.29 · 语音口述（录音停止后转写）

医师短时口述，停止录音后在本机 CPU 转写，核对后填入文本框，再走原有的四格分流。仅限模拟内容。

## 运行

```sh
python -m pip install -r requirements.txt -r requirements-voice.txt
python asr.py --setup      # 首次下载模型，约 240 MB
python -m flask --app guard run --host 127.0.0.1 --port 5192 --with-threads
```

用浏览器打开 <http://127.0.0.1:5192/>，展开「粘贴病历 / 拍照识别 / 语音口述」，点「开始口述」。没有麦克风时可选择 `samples/synthetic-voice/dictation.wav`。浏览器只在 `127.0.0.1`、`localhost` 或 HTTPS 页面开放麦克风。未装语音组件时，其余功能不受影响。

访问不了 huggingface.co 时，可用 `HF_ENDPOINT` 指定镜像，文件仍按固定 SHA-256 校验。模型也可放在其他目录，用 `GUARD_ASR_DIR` 指定。

## 行为

- 转写结果保持原文，不自动改字。读音接近已收录药名的片段会标出，由医师选择药名或保留原文。全部选完才能填入文本框。
- 「停用、停药、否认、既往」只在读音完全相同时提示，例如「婷用」。
- 两个字的药名只提示同音，避免把黄芩提示成黄芪。
- 在连续药味中，夹在已收录药名之间却对不上任何药名的两到四个字也会标出，例如「当归川刺生地黄」中的「川刺」。候选只取字形相近的药名，没有相近的就只提示回听。
- 连读的药名之间补顿号，便于拆行。听到三味以上时，可选「作为今日拟方填入」。
- 录音不写入磁盘。页面保留回放和转写原文，刷新后消失。尚未实现留档与修改记录。

## 已知边界

2026-12-26 用 30 段合成语音试测，共 36 处药名。正确写出 8 处，另有 19 处能给出正确候选，其余 9 处没有提示。

| 语音 | 正确写出 | 给出候选 | 没有提示 |
|---|---|---|---|
| 普通话 13 处 | 4 | 9 | 0 |
| 粤语 12 处 | 0 | 4 | 8 |
| 混合 11 处 | 4 | 6 | 1 |

整个药名漏听时不会有提示，须回听核对味数。

粤语目前不可靠，可能与合成语音质量有关，需用真人录音复测。未标出的药名、剂量和「没有／停用」也可能听错，须回听核对。以上不代表临床准确率。

## 模型

[SenseVoice-Small](https://github.com/FunAudioLLM/SenseVoice)（FunAudioLLM / 阿里巴巴通义实验室），使用 [sherpa-onnx 转换的 int8 版本](https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17)。权重适用 [FunASR 模型开源协议](https://github.com/modelscope/FunASR/blob/main/MODEL_LICENSE)，不随本仓库分发。示例语音由 Kokoro 合成，不含真人声音。

## 复验

```sh
python -m unittest test_asr
python flow29_smoke.py     # 需要 Playwright 和 Chromium
```

# Handoff：把逐幀語音機率公開成正式 API

- 日期：2026-12-01
- Repo：`~/git-clone/pyannote-onnx-community`，基準 `origin/main@3d2111d`
- 範圍：只改這個套件。voxelate 端的接法寫在最後一節，屬於下一步，不在這次範圍內。

## 為什麼要改

voxelate 的 batched 解碼要做「靜音切」：超過 28 s 的語音段，要在 [起點 + 10 s, 起點 + 28 s]
之間找語音機率最低的那一幀切開（main 的 `voxelate/core/inference/stt/faster_whisper_batched.py`
裡的 `_split_clips`／`_speech_scores`）。main 用的是 torch pyannote 的 `vad_model._segmentation`。
ifm 跑的是 torch-free 的 `standalone-cuda-onnx` profile，所以要改從這個套件拿逐幀機率。

這個套件已經在算這份資料，但只放在私有函式 `vad._stitched_speech_probability` 裡。
下游如果直接 import 私有函式，套件改名或改簽名時不會有任何警告，下游會在 runtime 才壞掉。
所以要把它公開成有契約、有測試的 API。

## 現況（`pyannote_onnx_community/vad.py`）

- `_stitched_speech_probability(audio, *, sample_rate, session, window_duration, window_step, batch_size=32)`
  回傳 `(speech_prob, frame_duration)`：
  - `speech_prob`：`float32`，shape `(n_frames,)`，值域 [0, 1]。計算方式是 powerset → multilabel，
    取 max，再對重疊的 window 取平均。
  - `frame_duration`：`window_duration / frames_per_window`。
  - 第 `i` 幀涵蓋 `[i * fd, (i + 1) * fd)`，`_segments_from_active_mask` 也是這樣換算時間。
  - 幀格會 clamp 在實際音訊長度內。空音訊回傳 `(empty, 0.0)`。
- 唯一的呼叫者是 `ONNXVoiceActivityDetection.__call__`。它固定傳入 `_WINDOW_DURATION=5.0`、
  `_WINDOW_STEP=0.5` 和 `self._seg`，再接 hysteresis 和 `_segments_from_active_mask`。
- 2026-12-01 在 h200 實測（2 threads）：只算機率的耗時和完整 VAD 幾乎相同，約 63–78 倍即時；
  60 s 片段約 0.8 s。可見成本全在 segmentation 模型，後處理不花時間。

## 建議的改法

在 `ONNXVoiceActivityDetection` 加一個公開方法，讓 `__call__` 改用它。私有函式保留，
當作實作細節。

```python
def speech_probability(self, audio) -> tuple[np.ndarray, float]:
    """Per-frame "anyone speaking" probability, the input ``__call__`` binarizes.

    ``audio`` is anything ``__call__`` accepts. Returns ``(prob, frame_duration)``:
    ``prob`` is float32 in [0, 1], frame ``i`` covers ``[i * frame_duration,
    (i + 1) * frame_duration)`` seconds from the start of ``audio``, and the grid
    never extends past the audio. Empty audio returns ``(empty array, 0.0)``.
    """
    wav = load_audio(audio, sample_rate=self.config.sample_rate)
    if wav.size == 0:
        return np.zeros(0, dtype=np.float32), 0.0
    return _stitched_speech_probability(
        wav,
        sample_rate=self.config.sample_rate,
        session=self._seg,
        window_duration=_WINDOW_DURATION,
        window_step=_WINDOW_STEP,
    )
```

`__call__` 改成先呼叫 `self.speech_probability(audio)`，後面的 hysteresis 和 mask 不變。

### 刻意不做的事

- **不加 `start`／`end` 參數。** 呼叫端自己切 ndarray，再把片段起點加回時間即可。
- **不開放 window、step、batch_size 參數。** 現在只有一組參數被驗證過，開放了就等於承諾
  其他組合也成立。
- **不新增回傳型別（dataclass）。** tuple 加上 docstring 契約就夠，跟現有回傳慣例一致。
- **不改 `_WINDOW_DURATION`／`_WINDOW_STEP`，不改任何數值行為。**

## 測試（`tests/unit/test_vad.py`，沿用 `_FakeSeg`）

1. **與私有函式 bit-exact。** 同一個 fake session、同一段音訊，`speech_probability` 的結果要和直接呼叫
   `_stitched_speech_probability(..., _WINDOW_DURATION, _WINDOW_STEP)` 用 `np.array_equal` 比對相等，
   `frame_duration` 也要相等。
2. **`__call__` 輸出不變。** 現有的 VAD 測試全部要過；若有 golden，也要過。
3. **空音訊。** 回傳 `(長度 0 的陣列, 0.0)`，dtype 是 float32。
4. **幀格不超出音訊。** 例如 3.2 s 的 clip（短於一個 window）要滿足
   `len(prob) * fd <= 3.2 + fd`，並涵蓋 sub-window clamp。
5. **值域。** `0 <= prob <= 1`。
6. **lazy session。** `tests/unit/test_lazy_sessions.py` 已經驗證建構時不建 session；確認第一次呼叫
   `speech_probability` 時才建（照現有寫法加一個 parametrize 即可）。
7. `tests/unit/test_public_api.py`：方法在 class 上，`__all__` 不需要變。

## 文件

- README 的 `## Usage` 在 VAD 範例下面補一段 `speech_probability` 的用法，寫明時間語意
  （第 `i` 幀從 `i * fd` 開始，時間相對於傳入音訊的開頭）。
- `pyproject.toml` 的 version 要不要從 `0.1.0` 升到 `0.2.0`，由你決定。voxelate 是用 commit SHA
  釘版本，不看 version 字串。

## 驗證

```bash
cd ~/git-clone/pyannote-onnx-community
.venv/bin/python -m pytest -q            # 目前基準：157 passed, 3 skipped
```

3 個 skip 是既有的（`onnx`、`pyannote.audio`、community-1 snapshot 不在本機），跟這次改動無關。
`tests/integration/test_concurrency.py` 要補跑的話，需要先 `pip install -e '.[test]'`，這會改動環境，
要先經過 Ben 同意。

## 下游（voxelate，下一步，不在這次範圍）

1. **升版。** 把 `pyproject.toml` 裡 `diarization-onnx` extra 的 SHA 換成這次的 commit，
   ifm 分支（`deploy/ifm-standalone`）和 main 兩邊都要換。
2. **adapter。** 在 `voxelate/core/inference/vad/pyannote_onnx.py` 的 `PyannoteOnnxVADProcessor`
   加一個方法，轉呼叫 `self._pipeline_for(cfg).speech_probability(audio_np)`。
3. **找切點。** 換掉 batched decoder 裡的 `_speech_scores`。對片段 `[vs, ve]` 取機率後，
   幀中心時間是 `times = vs + (np.arange(len(prob)) + 0.5) * fd`。main 的 torch 版用的是
   `sliding_window[i].middle`，同樣是幀中心。
4. **同一個檔不要算兩次。** vad_lid 的第一段 VAD 已經對整個檔算過一次機率，模型和音訊都一樣。
   把那份結果存成 `.npy`（1 小時約 0.85 MB），STT 那步直接讀，就能省下約「音檔長度 / 65」的 CPU 時間。
   要注意 vad_lid 和 stt 是兩個 Celery task，不一定在同一個 worker 上跑。
5. **一致性要先驗。** ONNX 這邊用 5 s window、0.5 s step；torch 那邊的 window 和 step 還沒查證。
   拿同一批音檔比較兩邊挑出的切點位置差多少，差異小於一個字的長度才算可以直接替換。
   若有落差，就用 asr-bench 的 long-form 評估決定要不要接受。

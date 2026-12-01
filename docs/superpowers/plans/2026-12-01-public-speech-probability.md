# 公開逐幀語音機率與相關 API — 實作計畫

來源 handoff：`docs/handoff/2026-12-01-public-speech-probability.md`（從 m3ultra 複製）
基準：`main@3d2111d`，`.venv/bin/python -m pytest -q` → 157 passed, 3 skipped（本機 2026-12-01 實測）

**目標：** voxelate 用到或即將用到的私有 API 一次轉正，給契約與測試，且不改任何數值行為。

1. `ONNXVoiceActivityDetection.speech_probability(audio)`：handoff 原案。
2. `ONNXVoiceActivityDetection.segments_from_probability(prob, frame_duration)`：handoff 沒寫，但下游第 4 步
   （vad_lid 算一次機率、存 `.npy`）需要「機率 → 語音段」，否則 vad_lid 自己的 VAD 會重算一次機率，或得 import
   私有的 `_hysteresis_binarize`／`_segments_from_active_mask`。
3. 頂層 re-export `resolve_onnx_path`：voxelate main 與 `deploy/ifm-standalone` 的 `vad/pyannote_onnx.py:48`、
   `sd/pyannote_onnx.py:117` 目前直接 import `pyannote_onnx_community._lib.resolve_onnx_path`。

---

## 設計

### `speech_probability(self, audio) -> tuple[np.ndarray, float]`

照 handoff：`load_audio` → 空音訊回 `(np.zeros(0, float32), 0.0)` → 否則呼叫 `_stitched_speech_probability(wav,
sample_rate=self.config.sample_rate, session=self._seg, window_duration=_WINDOW_DURATION, window_step=_WINDOW_STEP)`。

契約（docstring）：
- `prob` 為 float32，值域 [0, 1]，但容許 float32 的捨入誤差。三個 softmax 機率相加可能略大於 1；
  不 clip，以維持數值不變。
- 第 `i` 幀涵蓋 `[i*fd, (i+1)*fd)` 秒，時間相對於傳入音訊開頭。
- 幀數是 `max(round(duration / fd), 1)`，所以最後一幀可能略短於或略超出音訊尾端，但保證
  `len(prob) * fd <= duration + fd`。例如 `fd = 0.1` 時，3.26 s 得到 33 幀（到 3.3 s），單一 sample 也有 1 幀。
  handoff 寫「幀格不超出音訊」，不精確，這裡改用上面的說法。
- 空音訊回 `(empty, 0.0)`，而且不建 session。
- 機率依賴 window 上下文：從整段結果切出的區間，和直接拿該區間音訊算出的結果不同。這句同時寫進 docstring 和 README。

### `segments_from_probability(self, prob, frame_duration) -> Annotation`

- 用 `self.config` 的 `onset`／`offset`／`min_duration_on`／`min_duration_off`，不開放逐次覆寫。
  voxelate 已經是每次 `_pipeline_for(cfg)` 建新 detector，直接沿用。
- 回傳與 `__call__` 完全相同：`"SPEECH"` 的 `Annotation`，最後 `.support()`。
- `prob.size == 0` 或 `frame_duration == 0.0` → 空 `Annotation`。
- 時間相對於 `prob[0]`。呼叫端若切過陣列，自己 shift。
- 不碰 session。STT worker 讀快取機率時不能載入模型。

### `__call__` 改為組合

```python
def __call__(self, audio) -> Annotation:
    return self.segments_from_probability(*self.speech_probability(audio))
```

既有的兩段提前 return（`wav.size == 0`、`speech_prob.size == 0 or frame_duration == 0.0`）分別移入兩個新方法，
因此輸出完全相同。

### `resolve_onnx_path`

- `__init__.py` 從 `_lib` import 並加入 `__all__`。**handoff 測試第 7 點說 `__all__` 不用變，這裡刻意偏離。**
- 函式本體留在 `_lib`，`_lib.__all__` 不動。voxelate 已釘住的 SHA，以及它測試裡的
  `patch("pyannote_onnx_community._lib.resolve_onnx_path")`，都繼續有效。

### 版本

`0.1.0` → `0.2.0`（新增公開 API，minor bump；已確認升版）。要改兩處：`pyproject.toml:7`、
`pyannote_onnx_community/__init__.py:10`。本機的 `uv.lock:2270` 也記著 `0.1.0`，但它不在 git 版控內，這次不動；
要重新產生的話，另外取得同意後再跑 `uv lock`。

### 刻意不做

- 不開放 window／step／batch_size／start／end 參數；不新增回傳型別；不改 `_WINDOW_*` 或任何數值行為。
- 不把 `VADConfig`／`SDConfig` 提升到頂層（`config` 本身就是公開模組，voxelate 也從那裡 import）。
- 不動 SD 的私有函式（`_per_speaker_probability`、`_compute_fbank` 等），下游沒用到。

---

## 檔案

| 檔案 | 改動 |
| --- | --- |
| `pyannote_onnx_community/vad.py` | 新增兩個方法，`__call__` 改為組合 |
| `pyannote_onnx_community/__init__.py` | re-export `resolve_onnx_path`；`__version__` |
| `pyproject.toml` | version → 0.2.0 |
| `tests/unit/test_vad.py` | 新增 fakes 與測試 1–7 |
| `tests/unit/test_lazy_sessions.py` | `_FakeSession` 加 `run()`；新增測試 8–10 |
| `tests/unit/test_public_api.py` | 新增 1 個測試 |
| `README.md` | `## Usage` 補兩個方法與 `resolve_onnx_path` |

## 步驟

1. **先鎖住現行輸出**：在**未改動的** `vad.py` 上寫好測試 5（golden），確認它通過，然後才開始重構。
   golden 的數值在這一步定下來之後就不再改，重構後也不重新產生。最後回報時附上這次重構前的通過紀錄當證據。
2. 實作 `vad.py` 的兩個方法，並把 `__call__` 改為組合。
3. 補其餘測試、`__init__.py` re-export、版本號、README。
4. 跑驗證。

## 測試

新增一個 fake：`_GradedSeg`。
- **無狀態**：輸出只取決於輸入。測試 1 會先後呼叫公開方法和私有函式，用 RNG 的話兩次結果會不同。
- **分級**：每幀的語音機率取自該幀對應音訊的振幅。logits 設成 class 0 = 0、class 1 = `logit(q)`、其餘 = -30，
  因此 `prob ≈ q`。音訊用分段常數 0.1／0.5／0.9 表示 低／中／高 機率。
- **依位置變化**：class 1 的 logit 再加上依幀在 window 內位置變化的小斜坡（約 ±0.1）。這樣同一幀在不同 window
  裡的值不同，重疊平均和 `window_step` 才真的會影響結果。
- 各區段的邊界都放在 0.1 s 的倍數上，讓每一幀只落在單一區段裡。

`tests/unit/test_vad.py`：

1. 用 `_GradedSeg` 和測試 5 的音訊，`speech_probability` 與 `_stitched_speech_probability(..., _WINDOW_DURATION,
   _WINDOW_STEP)` 的結果以 `np.array_equal` 比對一致，`frame_duration` 也相等。
2. 空音訊 → 長度 0、dtype float32、`fd == 0.0`。
3. 幀格上界，parametrize 3.2 s、3.26 s、單一 sample 三種長度：斷言非空、`ndim == 1`、dtype float32，且
   `len(prob) * fd <= duration + fd`。3.26 s 另外斷言 `len == 33`，鎖住 round 的行為。
4. 值域：用 `_GradedSeg`，斷言非空，且 `prob.min() >= 0`、`prob.max() <= 1 + 1e-6`。
5. **`__call__` golden**：用 `_GradedSeg`，`VADConfig(onset=0.7, offset=0.3, min_duration_on=0.5,
   min_duration_off=0.4)`。0.1／0.5／0.9 三個等級與兩個閾值的距離都至少 0.05（扣掉斜坡後仍是如此），所以 golden
   不會因為浮點誤差而不穩定。約 17 s 的音訊依序包含：

   | 區段 | 等級 | 預期 |
   | --- | --- | --- |
   | 1–3 s | 高 | 保留 |
   | 3–4.5 s | 中，緊接在高之後 | 靠 hysteresis 維持 active，併入前段 |
   | 6–6.3 s | 高，0.3 s，短於 `min_duration_on` | 刪除 |
   | 8–10 s、10.2–12 s | 高，中間 0.2 s 低，短於 `min_duration_off` | 合併 |
   | 14–16 s | 中，前後都是低 | 永遠不觸發 |

   其餘時段都是低。在重構**之前**用現行程式產生輸出，把完整的 `(start, end, label)` 寫死在測試裡，邊界用
   `pytest.approx` 比對。用錯 onset／offset、兩者對調、min-duration 沒生效，都會讓這個測試失敗。
6. **組合 wiring**：`vad(audio) == vad.segments_from_probability(*vad.speech_probability(audio))`，而且結果多於一段。
   重構後兩邊是同一條路徑，所以這只檢查接線；輸出不變要靠測試 5 證明。
7. `segments_from_probability` 對 `prob.size == 0` 和 `fd == 0.0` 都回空 `Annotation`（parametrize 2 種）。

`tests/unit/test_lazy_sessions.py`（現有 `_FakeSession` 沒有 `run`，要補一個回傳 `(B, 50, 7)` logits 的 `run`）：

8. 預設建構 VAD → `created == []`；呼叫 `speech_probability(非空音訊)` 後 `len(created) == 1`。
9. 預設建構 VAD → 呼叫 `speech_probability(空音訊)` 後仍是 `created == []`。
10. 預設建構 VAD → 呼叫 `segments_from_probability(np.ones(10, float32), 0.1)` 後仍是 `created == []`。

`tests/unit/test_public_api.py`：

11. `pyannote_onnx_community.resolve_onnx_path is pyannote_onnx_community._lib.resolve_onnx_path`，且在 `__all__` 內。

## 驗證

```bash
.venv/bin/python -m pytest -q tests/unit/test_vad.py tests/unit/test_lazy_sessions.py tests/unit/test_public_api.py  # 迭代時
.venv/bin/python -m pytest -q    # 收尾
```

收尾預期 171 passed、3 skipped：基準 157，加上 14 個新的 pytest item（測試 3 有 3 個、測試 7 有 2 個、其餘各 1 個）。
實際數字以 collection 為準。

（repo 沒有設定 ruff，`.venv` 裡也沒裝，所以不跑 lint。）

既有 VAD 測試都不能動，必須照原樣通過。`__call__` 輸出不變的主要證據是測試 5。現有的 parity golden
（`tests/parity/`）沒有驗證完整的 VAD Annotation。
`tests/integration/test_concurrency.py` 需要 `pip install -e '.[test]'`，會改動環境，這次不跑，除非另外同意。

---

## 下游備註（voxelate，不在這次範圍）

- **升 SHA**：`diarization-onnx` extra 的 main 與 `deploy/ifm-standalone` 兩處都要改。
- **切點**：`vs`/`ve` 是秒，所以要寫 `sub = audio[int(vs*sr):int(ve*sr)]`；若是 int16 PCM mmap，先轉成
  `astype(float32) / 32768.0`（套件會拒收整數陣列）。接著呼叫 `self._pipeline_for(cfg).speech_probability(sub)`，
  幀中心 `times = vs + (arange(n) + 0.5) * fd`。
- **能力檢查**：`faster_whisper_batched.py::_split_clips` 目前用 `hasattr(self.vad_model, "_segmentation")` 判斷能不能
  拿機率。ONNX adapter 沒有這個屬性，只換掉 `_speech_scores` 的話，會靜默退回等分切段。這個判斷和取機率的接線
  要一起改，並加一個只有 `speech_probability`、沒有 `_segmentation` 的 fake 測試，確認實際用到最低機率切點，而不是
  `split_fallback_equal`。
- **`.npy` 快取**：要連 `frame_duration` 一起存，例如 `np.savez`。vad_lid 改成
  `speech_probability` → 存檔 → `segments_from_probability`，第一段 VAD 的輸出和現在 bit-exact 相同。
- **快取不等於片段重算**：STT 的 `_speech_scores` 和 adaptive LID 的 `_run_vad_on_range`（`[gs-0.5, ge+0.5]`）
  都是先裁切再推論。從整檔機率切出來的數值和片段重算不同，因為 window 上下文和起始網格都不一樣。所以 STT 改讀
  快取，是另一種切點來源：
  - 要另外驗證「整檔快取 vs 片段重算」，不能只驗 torch vs ONNX。
  - 切片從第 `k` 幀開始時，幀中心是 `(k + arange(n) + 0.5) * fd`，不能加任意的 `vs`。
- **`resolve_onnx_path`**：voxelate 若改成從頂層 import，函式內 lazy import 綁定的是頂層屬性，測試的 patch 目標
  也要一起改成 `pyannote_onnx_community.resolve_onnx_path`，否則 mock 不會生效。不改的話，維持 `_lib` 路徑仍然可用。
- **torch 與 ONNX 切點一致性**：照 handoff 第 5 點，先驗證再替換。

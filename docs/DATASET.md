# Báo Cáo Quy Trình Sinh Dữ Liệu Huấn Luyện — ToolFormer Telecom Tool-Calling

**Phiên bản:** 2026-07-16  
**Dự án:** ToolFormer — Fine-tuning Qwen3-4B cho telecom function-calling bằng RL (RC-GRPO)

> **CẬP NHẬT PIPELINE:** Pipeline sinh dữ liệu đã được chuyển sang **NeMo Data Designer** (xem §7). Các script cũ (`data_generator.py`, `prepare_data.py`, `generate_failures.py`) nằm trong `scripts/`. Hai pipeline dùng chung `build_datasets.py`, `src/toolformer/retrieval.py` và `validate_dataset.py`.

---

## Mục Lục

1. [Tổng Quan Kiến Trúc](#1-tổng-quan-kiến-trúc)
2. [Luồng Dữ Liệu Tổng Thể](#2-luồng-dữ-liệu-tổng-thể)
3. [Chi Tiết Từng Thành Phần](#3-chi-tiết-từng-thành-phần)
   - 3.1. `prepare_data.py` — Điều Phối Pipeline Stage 1
   - 3.2. `data_generator.py` — Sinh Dữ Liệu Tổng Hợp Qua LLM API
   - 3.3. `generate_failures.py` — Sinh Mẫu Lỗi Ba Tầng
   - 3.4. `validate_dataset.py` — Kiểm Tra Chất Lượng
   - 3.5. `clean_dataset.py` — Làm Sạch & Chuẩn Hóa
   - 3.6. `build_datasets.py` — Xây Dựng SFT & RCTP
   - 3.7. `generate_stage2_dataset.py` — Pipeline Stage 2: Sinh → Làm Sạch → Dựng GRPO & RC-GRPO
4. [Các Thành Phần Hỗ Trợ](#4-các-thành-phần-hỗ-trợ)
   - 4.1. `retrieval.py` — Truy Xuất Hàm & Giá Trị
   - 4.2. `value_catalog.py` — Quản Lý Danh Mục Giá Trị
   - 4.3. `vietnamese_normalizer.py` — Chuẩn Hóa Tiếng Việt
5. [Cấu Trúc Dữ Liệu Đầu Ra](#5-cấu-trúc-dữ-liệu-đầu-ra)
6. [Thống Kê & Phân Phối](#6-thống-kê--phân-phối)

---

## 1. Tổng Quan Kiến Trúc

Hệ thống sinh dữ liệu của ToolFormer được thiết kế theo kiến trúc _pipeline_ nhiều tầng, mỗi tầng đảm nhiệm một giai đoạn chuyên biệt:

```
╔═══════════════════════════════════════════════════════╗
║                NHÁNH 1: STAGE 1                       ║
║              SFT + RCTP SCRIPTS                       ║
╚═══════════════════════════════════════════════════════╝

                         ┌──────────────────────┐
                         │    prepare_data.py    │  ← Điều phối: schema → index → gen → clean → build
                         └──────────┬───────────┘
                                    │
          ┌─────────────────────────┼──────────────────────────┐
          ▼                         ▼                          ▼
 ┌──────────────────┐   ┌──────────────────────┐   ┌──────────────────────┐
 │  data_generator  │   │  validate_dataset +  │   │  generate_failures   │
 │  (LLM API)       │   │  clean_dataset       │   │  (Tier 1/2/3)        │
 └────────┬─────────┘   └──────────┬───────────┘   └──────────┬───────────┘
          │                        │                          │
          └────────────────────────┼──────────────────────────┘
                                   ▼
                    ┌──────────────────────────┐
                    │    build_datasets.py      │  ← gold + failures → SFT + RCTP
                    └──────────────────────────┘


╔═══════════════════════════════════════════════════════╗
║                NHÁNH 2: STAGE 2                       ║
║            GRPO + RC-GRPO SCRIPT                      ║
╚═══════════════════════════════════════════════════════╝

                    ┌──────────────────────────────┐
                    │ generate_stage2_dataset.py   │  ← Độc lập: sinh → clean → dedup → build
                    │ (data_generator → clean →    │
                    │  dedup vs stage1 → GRPO fmt) │
                    └──────────────────────────────┘
```

**Ba nguyên lý thiết kế chính:**

1. **Tách biệt giai đoạn (Staged pipeline):** Gold data, failure data, và training data được sinh ở các giai đoạn riêng biệt, có thể chạy độc lập hoặc theo chuỗi.
2. **Sinh dữ liệu tổng hợp (Synthetic generation):** Sử dụng LLM API (OpenRouter, OpenCode) để tạo cặp (query, ground_truth) mô phỏng câu hỏi thực tế từ kỹ sư mạng viễn thông.
3. **Xác thực nhiều lớp:** Mỗi mẫu dữ liệu được kiểm tra qua validate → clean → build, với các ràng buộc schema, kiểu dữ liệu, và tính nhất quán.

---

## 2. Luồng Dữ Liệu Tổng Thể

```
1. Chuẩn bị Schema
   │
   ├── Excel → parse_telecom_functions() → function_library.json
   │         (scripts/excel_parser.py)
   │
   ├── Split train/test
   │   - train: ~26 functions (ví dụ)
   │   - test:  ~5  functions (giữ riêng để eval)
   │
   └── Kết quả: function_schema_train.json, function_schema_test.json

2. Xây dựng Retrieval Index
   │
   ├── FunctionRetriever (BM25 + optional hybrid embedding)
   │   - index lưu tại data/generated/v2.0/retrieval_index/
   │   - encoder: codefuse-ai/F2LLM-v2-0.6B (cached local)
   │
   └── ArgumentValueRetriever (deterministic, không dùng embedding)
       - Danh mục giá trị: argument_values.json
       - Matching: code → label → token overlap

3. Sinh Gold Data (data_generator.py)
   │
   ├── LLM API (provider chain: OpenCode → OpenRouter)
   ├── 3 workflow types:
   │   - single_call  (70%): 1 function call
   │   - parallel     (20%): ≥2 function calls cùng lúc
   │   - abstention   (10%): model từ chối trả lời
   │
   └── Đầu ra: raw_train_dataset.jsonl, raw_test_dataset.jsonl

4. Làm Sạch & Kiểm Tra
   │
   ├── validate_dataset.py → validation_report.json
   ├── clean_dataset.py   → *_cleaned.jsonl + clean_report.json
   │
   └── Tiêu chí loại bỏ: workflow sai, call count sai, function không tồn tại,
       thiếu tham số bắt buộc, enum violation, type mismatch

5. Sinh Failure Data (generate_failures.py)
   │
   ├── Tier 1 (LLM): 15% mẫu → TelcoDatasetGenerator._call_failure()
   ├── Tier 2 (heuristic): catalog-aware inline
   ├── Tier 3 (legacy): __WRONG__ prefix fallback
   │
   └── Đầu ra: failures_dataset.jsonl
       - 4 loại lỗi: wrong_function, wrong_value, missing_arg, hallucinated_arg

═══════════════════════════════════════════════════════════════
NHÁNH 1: BUILD SFT & RCTP (prepare_data.py → build_datasets.py)
═══════════════════════════════════════════════════════════════

6. Build SFT & RCTP Datasets
   │
   ├── gold data + failures → build_datasets.py (gọi từ prepare_data.py)
   ├── build_sft_dataset()  → sft_dataset.jsonl    (gold only, chat format)
   ├── build_rctp_dataset() → rctp_dataset.jsonl   (gold + failures, reward=1/0)
   │
   └── Đầu ra cho Stage 1:
       - sft_dataset.jsonl          → SFTTrainer
       - rctp_dataset.jsonl        → RCTP-FT


═══════════════════════════════════════════════════════════════
NHÁNH 2: BUILD GRPO & RC-GRPO STAGE 2 (generate_stage2_dataset.py)
═══════════════════════════════════════════════════════════════

7. Sinh Gold Data Stage 2
   │
   ├── TelcoDatasetGenerator.generate(total=3500, train_split=1.0)
   ├── Provider chain: OpenCode → OpenRouter × 2
   ├── Enrich argument values
   │
   └── raw_stage2.jsonl

8. Clean & Dedup Stage 2
   │
   ├── clean_split() → raw_stage2_cleaned.jsonl
   ├── Dedup vs Stage 1 (query hash comparison)
   │
   └── ~3000 cleaned samples

9. Build GRPO & RC-GRPO
   │
   ├── build_grpo_dataset() → grpo_dataset_stage2.jsonl
   └── Copy → rcgrpo_dataset_stage2.jsonl (cùng format)

10. Đầu ra cho Stage 2:
    - grpo_dataset_stage2.jsonl   → GRPOTrainer
    - rcgrpo_dataset_stage2.jsonl → RCGRPOTrainer
```

---

## 3. Chi Tiết Từng Thành Phần

### 3.1. `prepare_data.py` — Điều Phối Pipeline Stage 1 (SFT + RCTP)

**Vị trí:** `scripts/prepare_data.py` (450 dòng)

**Chức năng:** Script đầu vào của pipeline Stage 1 — điều phối: nạp schema → tách train/test → xây retrieval index → sinh dữ liệu tổng hợp → làm giàu argument values → validate → clean → gen failures → build SFT & RCTP datasets.

**Luồng xử lý chi tiết:**

| Bước | Mô tả | Tham số CLI |
|------|-------|-------------|
| 1. Nạp function library | Ưu tiên: `--train-schema` + `--test-schema` > `--schema` > `--excel` > `function_library.json` mặc định | `--schema`, `--excel` |
| 2. Tách train/test | Dùng `test_funcs` list hoặc random `reserved_test_functions` (mặc định: 5) | — |
| 3. Xây retrieval index | Khởi tạo `FunctionRetriever` (BM25/hybrid), save pickle | — |
| 4. Sinh dataset | `TelcoDatasetGenerator.generate()` với config từ YAML | `--skip-generation`, `--total`, `--model` |
| 5. Làm giàu argument values | `ArgumentValueRetriever.retrieve_for_functions()` cho mỗi mẫu | `--skip-enrichment` |
| 6. Validate & Clean | Gọi `validate_dataset.py` + `clean_dataset.py` | — |
| 7. Sinh failures | Gọi `generate_failures.py` → `failures_dataset.jsonl` | — |
| 8. Build SFT & RCTP | Gọi `build_datasets.py` → `sft_dataset.jsonl` + `rctp_dataset.jsonl` | — |

**Đầu ra cuối cùng của `prepare_data.py`:**
- `train_dataset_cleaned.jsonl` — gold data đã làm sạch
- `test_dataset_cleaned.jsonl` — gold test data
- `failures_dataset.jsonl` — failure trajectories
- `sft_dataset.jsonl` — SFT format cho `SFTTrainer`
- `rctp_dataset.jsonl` — RCTP trajectories cho RCTP-FT

**Cấu hình:** Đọc từ `config/base_config.yaml` qua OmegaConf, với override CLI. Các section:
- `data`: paths (train_schema, test_schema, argument_values, processed_dir)
- `dataset_generation`: LLM provider, model, workers, RPM, temperature
- `retrieval`: method (bm25/hybrid), encoder_model, top_k_values

**Cơ chế fallback schema:**
```python
# Ưu tiên:
1. --train-schema + --test-schema  (đã tách sẵn)
2. --schema                        (tự động tách)
3. --excel                         (parse → JSON → tách)
4. data/generated/v2.0/function_library.json  (có sẵn)
```

---

### 3.2. `data_generator.py` — Sinh Dữ Liệu Tổng Hợp Qua LLM API

**Vị trí:** `scripts/data_generator.py` (1443 dòng)

**Lớp chính:** `TelcoDatasetGenerator`

**3.2.1. Kiến trúc Provider Chain**

Hỗ trợ đa nhà cung cấp API qua lớp `_APIClient`:

| Provider | Thư viện | Đặc điểm |
|----------|----------|----------|
| `openai` | `openai.OpenAI` | Base URL tùy chỉnh |
| `openrouter` | `openai.OpenAI` | Header HTTP-Referer + X-OpenRouter-Title |
| `opencode` | `openai.OpenAI` | Base URL `https://opencode.ai/zen/v1` |
| `anthropic` | `anthropic.Anthropic` | Messages API |
| `google` | `google.generativeai` | Generate content |
| `together` | `openai.OpenAI` | Base URL tùy chỉnh |
| `cerebras` | `openai.OpenAI` | — |
| `groq` | `openai.OpenAI` | — |
| `mistral` | `mistralai.Mistral` | Chat completion |

**3.2.2. Hệ thống Rate Limiting & Circuit Breaker**

Lớp `_RateState` quản lý 3 cơ chế:

1. **Rate limit tracking:** Đọc header `x-ratelimit-remaining`, `x-ratelimit-reset`, `x-ratelimit-limit` từ response
2. **Exponential backoff:** Cho 429: 8s → 16s → 30s → 60s → 120s. Cho lỗi khác: 2s → 4s → 8s
3. **Circuit breaker:** Mở circuit sau 3 lần 429 liên tiếp, cooldown 60s → nhân đôi mỗi lần (tối đa 480s)
4. **Jitter:** ±20% thời gian chờ sau mỗi lần retry

**3.2.3. Workflow Generation**

Ba workflow template prompt:

| Workflow | Template | Call count | Mục đích |
|----------|----------|------------|----------|
| `single_call` | `_SINGLE_CALL_TEMPLATE` | 1 | Một function call trả lời query |
| `parallel` | `_PARALLEL_CALL_TEMPLATE` | ≥2 (2-4 funcs) | Nhiều call độc lập trong một turn |
| `abstention` | `_ABSTENTION_TEMPLATE` | 0 | Model từ chối / yêu cầu thêm thông tin |

Mỗi template yêu cầu LLM trả về JSON array, với cấu trúc:
```json
{
  "query": "Câu hỏi bằng tiếng Việt",
  "workflow_type": "single_call|parallel|abstention",
  "ground_truth": {
    "calls": [{"function": "...", "arguments": {...}}],
    "reasoning": "...",
    "refusal_message": "..."  // chỉ cho abstention
  }
}
```

**3.2.4. Cơ chế Checkpoint & Resume**

- Mỗi workflow type có file checkpoint riêng (`checkpoint_{workflow_type}.jsonl`)
- Checkpoint ghi lại `task_key` (định danh task) và `sample_count`
- Khi resume, bỏ qua các task đã hoàn thành dựa trên task_key
- Checkpoint periodic sau mỗi 50 mẫu mới

**3.2.5. Argument Value Enrichment**

Phương pháp ghép giá trị tham số deterministic, không dùng embedding:

| Priority | Điều kiện | Score |
|----------|-----------|-------|
| 1. Code trong query | `"HNI"` trong query | 0.85-1.0 (tỉ lệ với độ dài code) |
| 2. Label substring | `"ha noi"` trong query | 0.95 |
| 3. Alt_label substring | `"hanoi"` trong query | 0.90 |
| 4. Token overlap | Từ chung giữa query và label | 0.25-0.70 |
| Mặc định | — | 0.0 |

**3.2.6. Prompt Engineering — Context về viễn thông Việt Nam**

System prompt chứa danh sách đầy đủ:
- **KPI codes:** 15 chỉ số (call_setup_success_rate, call_drop_rate, data_traffic_volume...)
- **Location codes:** 45+ địa điểm (tỉnh/thành phố Việt Nam, quốc gia, khu vực)
- **Unit codes:** 9 đơn vị Viettel (VCS, IDC, VTM, VAI, VTPost...)

---

### 3.3. `generate_failures.py` — Sinh Mẫu Lỗi Ba Tầng

**Vị trí:** `scripts/generate_failures.py` (920 dòng)

**3.3.1. Kiến trúc Hybrid Three-Tier**

```
Tier 1 (LLM API)
   │ 15% mẫu, có rate limiting (TokenBucket)
   │ TelcoDatasetGenerator._call_failure()
   ▼
Thành công? ──YES──→ Dùng kết quả LLM
   │
   NO
   ▼
Tier 2 (Heuristic Inline)
   │ 100% mẫu, không tốn API
   │ Catalog-aware: chọn function sai, giá trị sai từ catalog thật
   ▼
Thành công? ──YES──→ Dùng kết quả heuristic
   │
   NO
   ▼
Tier 3 (Legacy Fallback)
   │ __WRONG__ prefix + random selection
   └──→ Luôn thành công (guaranteed fallback)
```

**3.3.2. Bốn Loại Lỗi (FAILURE_TYPES)**

| Loại | Mô tả | Tier 2 Strategy | Tier 3 Strategy |
|------|-------|-----------------|-----------------|
| `wrong_function` | Chọn sai function | Pick từ retrieved_functions khác gold_fn, fill required args từ catalog | Pick random function khác gold_fn, prefix `__WRONG__` |
| `wrong_value` | Dùng sai argument value | Giữ đúng fn, chọn code khác từ catalog cho 1 param | Prefix `__WRONG__` vào tất cả values |
| `missing_arg` | Thiếu tham số không bắt buộc | Bỏ 1 non-required param khỏi gold_args | Bỏ 1 param ngẫu nhiên |
| `hallucinated_arg` | Thêm tham số không có trong schema | Thêm param từ pool `HALLUCINATED_PARAMS` (8 params) | Thêm param + value ngẫu nhiên |

**3.3.3. Rate Limiting — TokenBucket**

```python
class TokenBucket:
    """Thread-safe token bucket cho Tier 1 LLM calls."""
    - rate_per_sec = requests_per_minute / 60
    - max_tokens = requests_per_minute (burst capacity 1 phút)
    - acquire(): block cho đến khi có token
```

**3.3.4. Reasoning Pool (tiếng Việt)**

Mỗi loại lỗi có pool reasoning riêng, ví dụ:
- `wrong_function`: "Mô hình đã chọn sai hàm do nhầm lẫn ngữ nghĩa câu hỏi."
- `wrong_value`: "Mô hình đã chọn sai tham số do không khớp giá trị catalog."

---

### 3.4. `validate_dataset.py` — Kiểm Tra Chất Lượng

**Vị trí:** `scripts/validate_dataset.py` (669 dòng)

**3.4.1. Các Kiểm Tra (Validators)**

| Validator | Mô tả | Chi tiết |
|-----------|-------|----------|
| `check_required_fields` | 7 field bắt buộc | id, query, workflow_type, ground_truth, retrieved_functions, split, retrieved_argument_values |
| `check_id` | UUID format | `^[0-9a-f]{8}-...-{12}$` |
| `check_query` | Non-empty string | — |
| `check_workflow_type` | Giá trị hợp lệ | single_call, parallel, sequential, abstention |
| `check_split` | Split hợp lệ | train, test |
| `check_ground_truth` | Cấu trúc calls + reasoning | Mỗi call phải có function + arguments |
| `check_function_name` | Tồn tại trong library | Cross-check với function_library |
| `check_ground_truth_calls_args` | Schema conformance | Required params, enums, date format YYYY-MM-DD |
| `check_retrieved_functions` | Không empty (trừ abstention) | 0-5 items, mỗi item trong library |
| `check_retrieved_argument_values` | Cấu trúc & score range | code, label, group, score ∈ [0, 1] |
| `check_calls_nonempty` | Non-abstention phải có calls | — |
| `check_duplicate_ids` | Unique ID across splits | — |
| `check_cross_split_function_leakage` | Train chỉ gọi train functions | — |

**3.4.2. Đầu Ra**

```
validation_report.json:
{
  "summary": { "total": ..., "passed": ..., "failed": ... },
  "duplicate_ids": [...],
  "cross_split_leaks": [...],
  "train": { "total": ..., "passed": ..., "failed": ..., "samples": [...] },
  "test":  { "total": ..., "passed": ..., "failed": ..., "samples": [...] }
}
```

---

### 3.5. `clean_dataset.py` — Làm Sạch & Chuẩn Hóa

**Vị trí:** `scripts/clean_dataset.py` (424 dòng)

**3.5.1. Quy trình xử lý (`clean_split`)**

1. **Parse JSONL:** Đọc từng dòng, báo cáo dòng lỗi JSON
2. **Deduplicate:** Theo trường `id` (giữ bản đầu tiên)
3. **Validate 13 checks:**
   - `workflow_type` ∈ {single_call, parallel, abstention}
   - `call count` khớp workflow (1 / ≥2 / 0)
   - Mỗi call: function name tồn tại, arguments là dict
   - Mỗi arg key: phải nằm trong schema parameters
   - Required params: không null, không empty
   - Enum values: khớp chính xác
   - Type check: integer params phải là int hoặc digit string
4. **Standardize:** Strip `function_name` (legacy top-level), `ground_truth.workflow` (legacy)
5. **Output:** `clean_report.json` + `{split}_dataset_cleaned.jsonl`

**3.5.2. Clean Report Structure**

```json
{
  "[split_name]": {
    "input": {
      "total_lines": ...,
      "malformed_json_lines_count": ...,
      "duplicate_ids_count": ...
    },
    "output": { "valid_samples": ... },
    "dropped": {
      "total": ...,
      "by_reason": { "invalid_workflow_type": N, "missing_ground_truth": N, ... },
      "sample_ids_by_reason": { ... }
    },
    "workflow_distribution": { "before": {...}, "after": {...} }
  },
  "summary": {
    "total_input_lines": ...,
    "total_valid_output": ...,
    "total_dropped": ...,
    "dropped_rate": "...%"
  }
}
```

---

### 3.6. `build_datasets.py` — Xây Dựng SFT & RCTP

**Vị trí:** `scripts/build_datasets.py` (1040 dòng)

**Chức năng:** Script xây dựng SFT và RCTP datasets từ gold data + failures. Được gọi bởi `prepare_data.py` trong pipeline Stage 1, và cũng có thể chạy độc lập.

**Usage độc lập:**
```bash
python scripts/build_datasets.py \
    --input-base data/generated/v2.0/train_dataset_cleaned.jsonl \
    --input-failures data/generated/v2.0/failures_dataset.jsonl \
    --output-dir outputs/datasets
```

**3.6.1. Định Dạng Đầu Ra (Stage 1)**

| Dataset | Builder | Cấu trúc mỗi record | Trainer |
|---------|---------|---------------------|---------|
| **SFT** | `build_sft_dataset()` | `{"text": "<chat_format>", "_source_id": ...}` | `SFTTrainer` |
| **RCTP** | `build_rctp_dataset()` | `{"prompt_messages": [...], "response_text": "...", "reward": 0\|1}` | RCTP-FT |

Lưu ý: `build_datasets.py` cũng có `build_grpo_dataset()` nhưng Stage 1 không dùng GRPO format.

**3.6.2. Chat Template (không dùng tokenizer)**

```python
def apply_chat_template(messages, add_generation_prompt=False):
    # Định dạng Qwen chat template:
    # <|im_start|>role\ncontent\n<|im_end|>\n
    # Với add_generation_prompt=True: thêm <|im_start|>assistant\n
```

Roles: `system`, `user`, `assistant`, `tool`, `retriever`

**3.6.3. System Prompt**

Prompt hệ thống mô tả chi tiết:
- Nhiệm vụ: trợ lý vận hành mạng viễn thông
- Input: query + available functions (retriever block) + argument values
- Output format bắt buộc:
  ```xml
  <reasoning>
  Step-by-step analysis...
  </reasoning>
  <tool_call>
  {"function": "...", "arguments": {...}}
  </tool_call>
  ```

**3.6.4. RCTP Trajectory Format**

`Trajectory` dataclass với:
- `prompt_messages`: list[dict] — system + user + retriever messages
- `response_text`: str — gold (reward=1) hoặc failure (reward=0) response
- `reward`: int — 0 hoặc 1
- `reward_token`: str — tự động tính từ reward (`<|high_reward|>` / `<|low_reward|>`)

**3.6.5. Validation (tích hợp trong `main()`)**

Mỗi dataset được validate trước khi ghi:
- **SFT:** Kiểm tra `text` field, markers system/user/assistant, kết thúc `<|im_end|>`, function names
- **RCTP:** Kiểm tra prompt_messages, response_text (bắt đầu `<reasoning>`, có `<tool_call>`), reward ∈ {0,1}

**Input → Output:**

```
train_dataset_cleaned.jsonl ──┐
                               ├── build_sft_dataset()  → sft_dataset.jsonl
failures_dataset.jsonl     ──┤
                               └── build_rctp_dataset() → rctp_dataset.jsonl
```

**Đầu ra cho Stage 1:**
| File | Records | Nguồn |
|------|---------|-------|
| `sft_dataset.jsonl` | 3,553 | Gold samples → chat format |
| `rctp_dataset.jsonl` | 6,596 | Gold + failures → Trajectory[] |

---

### 3.7. `generate_stage2_dataset.py` — Pipeline Stage 2: Sinh → Làm Sạch → Dựng GRPO & RC-GRPO

**Vị trí:** `scripts/generate_stage2_dataset.py` (251 dòng)

**Chức năng:** Script độc lập sinh GRPO và RC-GRPO cho Stage 2. **Không phụ thuộc vào Stage 1 ngoại trừ dedup query hash.** Tự sinh dữ liệu gold mới, tự clean, tự build GRPO format.

**Provider Chain:**
```
1. OpenCode (deepseek-v4-flash-free)  — 16 workers, 120 RPM
2. OpenRouter (openrouter/free)       — 2 workers, 15 RPM
3. OpenRouter (openai/gpt-oss-120b)   — 2 workers, 15 RPM
```

**Luồng xử lý chi tiết:**

| Bước | Mô tả |
|------|-------|
| 1. Verify inputs | Kiểm tra train_schema, test_schema, argument_values tồn tại |
| 2. Build retriever | `FunctionRetriever` hybrid (để retrieval realistic trong generation) |
| 3. Provider chain loop | Thử từng provider, dùng provider đầu tiên thành công |
| 4. Generate 3500 samples | `TelcoDatasetGenerator.generate(total=3500, train_split=1.0)` |
| 5. Enrich argument values | `_enrich_argument_values()` cho mỗi mẫu |
| 6. Serialize raw | `raw_stage2.jsonl` |
| 7. Clean | `clean_split()` → validate & standardize |
| 8. Dedup vs Stage 1 | Loại bỏ mẫu trùng query hash với `stage1_query_hashes.json` |
| 9. Build GRPO | `build_grpo_dataset()` → `{"prompt", "ground_truth", "query", "workflow_type"}` |
| 10. Copy → RC-GRPO | `shutil.copy2()` → `rcgrpo_dataset_stage2.jsonl` |

**Sự khác biệt với Stage 1:**
| Thuộc tính | Stage 1 (SFT/RCTP) | Stage 2 (GRPO/RC-GRPO) |
|------------|-------------------|------------------------|
| Script chính | `prepare_data.py` + `build_datasets.py` | `generate_stage2_dataset.py` |
| Sinh dữ liệu mới | ✅ Có | ✅ Có |
| Sinh failures | ✅ Có (3-tier) | ❌ Không |
| Dedup vs Stage 1 | — | ✅ Loại trùng query hash |
| Định dạng đầu ra | SFT chat + RCTP trajectory | GRPO prompt/ground_truth |
| Tỷ lệ train/test | 70/30 | 100/0 (train_split=1.0) |

**Đầu ra:**
| File | Records | Ghi chú |
|------|---------|---------|
| `raw_stage2.jsonl` | ~3500 | Raw enriched samples |
| `raw_stage2_cleaned.jsonl` | ~3000 | Sau clean + dedup |
| `grpo_dataset_stage2.jsonl` | ~3000 | GRPO format (prompt + ground_truth) |
| `rcgrpo_dataset_stage2.jsonl` | ~3000 | Copy từ GRPO (chỉ khác tên) |

**Cách chạy:**
```bash
python scripts/generate_stage2_dataset.py
```

---

## 4. Các Thành Phần Hỗ Trợ

### 4.1. `retrieval.py` — Truy Xuất Hàm & Giá Trị (603 dòng)

**`FunctionRetriever`** — Truy xuất function dựa trên BM25/hybrid:

```
Input: query tiếng Việt
  ↓
normalize_vietnamese() + expand_synonyms()
  ↓
[BM25] tokenize → BM25Okapi.get_scores()
  ↓
[Hybrid] BM25 score * 0.5 + embedding cosine * 0.5
  ↓
min-max normalization
  ↓
Top-k function names
```

- Search text: function name + description + parameter names + descriptions + tags + examples
- Encoder model: `codefuse-ai/F2LLM-v2-0.6B` (cached local tại `.cache/encoders/`)
- Persistence: pickle save/load (bỏ encoder trước khi serialize)

**`ArgumentValueRetriever`** — Truy xuất giá trị tham số deterministic:

```
Input: query + function_schema
  ↓
Với mỗi parameter:
  1. Date params (from_date, to_date) → regex extraction
  2. data_level → regex extraction
  3. Catalog lookup:
     - Small enum (≤12 values) → return ALL
     - Large catalog → normalized alias matching + token overlap scoring
  ↓
Output: {param_name → [ValueMatch(code, label, group, score), ...]}
```

**`TelcoRetriever`** — Kết hợp cả function + value retrieval:
```python
result = retriever.retrieve(query, function_library, k=5)
# result.function_names    → ["get_kpi", "get_network_status", ...]
# result.argument_values   → {"location_code": [ValueMatch(...), ...]}
# result.extracted_dates   → {"from_date": "2026-01-01", "to_date": "2026-06-30"}
# result.extracted_data_level → "month"
```

### 4.2. `value_catalog.py` — Quản Lý Danh Mục Giá Trị

**Các lớp:**
- `CatalogEntry`: Một giá trị khả dụng (code, label, group, alt_label, _norm_label, _label_tokens, _aliases)
- `ValueMatch`: Kết quả matching (code, label, group, score)
- `ValueCatalog`: Quản lý lookup cho một parameter type

**Matching priority (8 levels):**
1. Exact code → query (score 0.85-1.0)
2. Full label substring → query (0.95)
3. Alt_label substring → query (0.90)
4. Alias match (0.88)
5. Alias table reverse lookup (0.85)
6. Token overlap (0.25-0.70)
7. Character bigram similarity (0.20-0.50)
8. → 0.0

**Vietnamese abbreviation expansion:**
```python
_VN_SYNONYMS = {
    "tp": "thanh pho", "tphcm": "thanh pho ho chi minh",
    "hcm": "ho chi minh", "hn": "ha noi", "sg": "sai gon", ...
}
```

### 4.3. `vietnamese_normalizer.py` — Chuẩn Hóa Tiếng Việt

**Pipeline normalization:**
1. Lowercase
2. Vietnamese char map (đ→d, ơ→o, ư→u)
3. NFKD decomposition (tách ký tự tổ hợp: ắ → a + combining mark)
4. Loại bỏ combining characters (diacritics)
5. Loại bỏ non-alphanumeric (trừ spaces)
6. Collapse whitespace + strip

Kết quả: `"Hà Nội"` → `"ha noi"`, `"Thành phố Hồ Chí Minh"` → `"thanh pho ho chi minh"`

---

## 5. Cấu Trúc Dữ Liệu Đầu Ra

### 5.1. DataSample (định dạng JSONL chung)

```json
{
  "id": "uuid4",
  "query": "Cho tôi xem tốc độ mạng 4G tại Hà Nội tháng 6/2026",
  "workflow_type": "single_call",
  "ground_truth": {
    "calls": [
      {
        "function": "get_network_speed",
        "arguments": {
          "location_code": "HNI",
          "tech_type": "4G",
          "from_date": "2026-06-01",
          "to_date": "2026-06-30"
        }
      }
    ],
    "reasoning": "Người dùng muốn xem tốc độ mạng 4G tại Hà Nội trong tháng 6/2026..."
  },
  "retrieved_functions": ["get_network_speed", "get_kpi", ...],
  "retrieved_argument_values": {
    "location_code": [
      {"code": "HNI", "label": "Hà Nội", "group": "province", "score": 0.95, "alt_label": "Ha Noi"}
    ],
    "tech_type": [
      {"code": "4G", "label": "4G LTE", "group": "technology", "score": 1.0, "alt_label": ""}
    ]
  },
  "split": "train"
}
```

### 5.2. Định dạng Training

**SFT format:**
```json
{
  "text": "<|im_start|>system\n...\n<|im_end|>\n<|im_start|>user\n...\n<|im_end|>\n<|im_start|>assistant\n<reasoning>\n...\n</reasoning>\n<tool_call>\n{\"function\": \"...\", \"arguments\": {...}}\n</tool_call>\n<|im_end|>",
  "_source_id": "..."
}
```

**GRPO/RC-GRPO format:**
```json
{
  "prompt": "<|im_start|>system\n...\n<|im_end|>\n<|im_start|>user\n...\n<|im_end|>\n<|im_start|>retriever\n...\n<|im_end|>\n<|im_start|>assistant\n",
  "ground_truth": "{\"calls\": [...], \"reasoning\": \"...\"}",
  "query": "...",
  "workflow_type": "single_call",
  "_source_id": "..."
}
```

**RCTP format:**
```json
{
  "prompt_messages": [
    {"role": "system", "content": "..."},
    {"role": "user", "content": "..."},
    {"role": "retriever", "content": "..."}
  ],
  "response_text": "<reasoning>\n...\n</reasoning>\n<tool_call>\n...\n</tool_call>",
  "reward": 1,
  "_source_id": "..."
}
```

### 5.3. Failure Record Format

```json
{
  "id": "sample-uuid",
  "query": "...",
  "workflow_type": "single_call",
  "ground_truth": {
    "calls": [{"function": "wrong_function", "arguments": {"wrong": "args"}}],
    "reasoning": "Mô hình đã chọn sai hàm do nhầm lẫn ngữ nghĩa câu hỏi.",
    "refusal_message": null
  },
  "retrieved_functions": [...],
  "retrieved_argument_values": {...},
  "split": "train",
  "failure_type": "wrong_function"
}
```

---

## 6. Thống Kê & Phân Phối

### 6.1. Workflow Distribution

| Workflow | Ratio | Call Count |
|----------|-------|------------|
| `single_call` | 70% | 1 function call |
| `parallel` | 20% | 2-4 function calls |
| `abstention` | 10% | 0 function calls |

### 6.2. Failure Types (RCTP)

| Failure Type | Ratio target | Mô tả |
|-------------|-------------|-------|
| `wrong_function` | 25% | Chọn sai function |
| `wrong_value` | 25% | Sai argument value |
| `missing_arg` | 25% | Thiếu tham số |
| `hallucinated_arg` | 25% | Thêm tham số không có thật |

Tỷ lệ LLM Tier 1: **15%** mẫu (phần còn lại dùng heuristic + legacy fallback)

### 6.3. Dataset Sizes (v1.0_k5)

| File | Records | Pipeline | Định dạng |
|------|---------|----------|-----------|
| `train_dataset_cleaned.jsonl` | 3,553 | Stage 1: `prepare_data.py` | DataSample |
| `test_dataset_cleaned.jsonl` | 2,075 | Stage 1: `prepare_data.py` | DataSample |
| `sft_dataset.jsonl` | 3,553 | Stage 1: `prepare_data.py` → `build_datasets.py` | Chat format |
| `rctp_dataset.jsonl` | 6,596 | Stage 1: `prepare_data.py` → `build_datasets.py` | Trajectory[] |
| `failures_dataset.jsonl` | 3,043 | Stage 1: `prepare_data.py` → `generate_failures.py` | DataSample + failure_type |
| `grpo_dataset_stage2.jsonl` | ~3,000 | Stage 2: `generate_stage2_dataset.py` | GRPO prompt/ground_truth |
| `rcgrpo_dataset_stage2.jsonl` | ~3,000 | Stage 2: `generate_stage2_dataset.py` | Copy of GRPO |

### 6.4. Cleaning Rate

Khoảng **~11%** mẫu bị loại bỏ qua giai đoạn cleaning, chủ yếu do:
- `invalid_workflow_type`
- `missing_ground_truth`
- `unknown_function` (function name không tồn tại trong library)
- `missing_required_argument`
- `enum_violation`
- `calls_not_list`

### 6.5. Token Statistics

| Metric | Giá trị |
|--------|---------|
| Max prompt length | 7,680 tokens |
| Max completion length | 512 tokens |
| vLLM max model length | 8,192 tokens |
| Data gen max tokens | 8,192 tokens (provider chain) |
| Max actual prompt | 5,476 tokens |

---

## Phụ Lục: Sơ Đồ Luồng Chi Tiết

```mermaid
graph TD
    A[Excel / JSON Schema] --> B[prepare_data.py]
    B --> C[function_library.json]
    B --> D[function_schema_train.json]
    B --> E[function_schema_test.json]
    B --> F[FunctionRetriever Index]

    C --> G[validate_dataset.py]
    D --> G
    E --> G

    D --> H[data_generator.py]
    E --> H
    H --> I[raw_train_dataset.jsonl]
    H --> J[raw_test_dataset.jsonl]

    I --> K[clean_dataset.py]
    J --> K
    K --> L[train_dataset_cleaned.jsonl]
    K --> M[test_dataset_cleaned.jsonl]
    K --> N[clean_report.json]

    L --> O[generate_failures.py]
    O --> P[failures_dataset.jsonl]

    subgraph "Pipeline 1: prepare_data → SFT + RCTP"
        L --> Q[build_datasets.py]
        M --> Q
        P --> Q
        Q --> R[sft_dataset.jsonl]
        Q --> S[rctp_dataset.jsonl]
    end

    subgraph "Pipeline 2: generate_stage2_dataset → GRPO + RC-GRPO Stage 2"
        Z[generate_stage2_dataset.py]
        Z --> AA[grpo_dataset_stage2.jsonl]
        Z --> AB[rcgrpo_dataset_stage2.jsonl]
    end

    L -.->|query_hashes| Z
```

---

*Báo cáo được tạo từ phân tích mã nguồn của 7 scripts chính: `prepare_data.py`, `data_generator.py`, `generate_stage2_dataset.py`, `validate_dataset.py`, `clean_dataset.py`, `build_datasets.py`, `generate_failures.py`, và 3 scripts hỗ trợ: `retrieval.py`, `value_catalog.py`, `vietnamese_normalizer.py`.*

---

## 7. Pipeline Mới: NeMo Data Designer

> Cập nhật 2026-07-16 — pipeline sinh dữ liệu được chuyển sang NVIDIA NeMo Data Designer v0.8.0.
> `run_nemo_pipeline.py` thay thế `data_generator.py`, `generate_failures.py`, `prepare_data.py`.

### Kiến trúc

```
function_library.json ──┐
                        ▼
           ┌─────────────────────────────┐
           │ run_nemo_pipeline.py        │
           │  • Tải function_library.json │
           │  • Xây seed DataFrame        │
           │  • Cấu hình DataDesigner     │
           │  • Gọi DataDesigner.create() │
           └──────────┬──────────────────┘
                      │ output JSONL
                      ▼
           ┌─────────────────────────────┐
           │ build_datasets.py (giữ nguyên)│
           │ + validate_dataset.py        │
           └─────────────────────────────┘
```

### Thành phần mới

| File | Vai trò | Thay thế |
|------|---------|----------|
| `scripts/run_nemo_pipeline.py` | Orchestrator chính — xây seed rows, cấu hình model, chạy Data Designer | `prepare_data.py`, `data_generator.py`, `generate_failures.py` |
| `src/toolformer/nemo_gym_env/` | Gymnasium environment cho RL evaluation | `evaluate_retriever.py` |
| `config/nemo/model_configs.yaml` | Cấu hình model provider + inference params | `config/base_config.yaml` |
| `config/nemo/prompts/generate.j2` | Jinja2 prompt template cho generation | `data_generator.py` inline templates |
| `config/nemo/prompts/failure_generation.j2` | Jinja2 template cho failure generation | `generate_failures.py` |
| `config/nemo/prompts/judge_rubric.j2` | Scoring rubric cho LLM-as-judge | — |
| `config/nemo/seed/` | Few-shot seed examples (3 mẫu mỗi loại) | — |

### Cách chạy

```bash
.venv\Scripts\activate
python scripts/run_nemo_pipeline.py --output outputs/nemo/train_dataset.jsonl
```

### Workflow distribution

Giống pipeline cũ:
- `single_call`: 65% — 1 function call
- `parallel`: 25% — ≥2 function calls
- `abstention`: 10% — model từ chối

### So sánh với pipeline cũ

| Tiêu chí | Pipeline cũ | Pipeline mới (NeMo) |
|-----------|----------------------|---------------------|
| Cấu hình | OmegaConf YAML | DataDesignerConfigBuilder Python API |
| Prompt | F-string trong Python | Jinja2 template riêng |
| Model provider | OpenRouter chain → OpenCode | Data Designer provider (openai) |
| Seed data | Không | 237 rows từ v1.0 gold |
| Validation | validate_dataset.py | validate_dataset.py (giữ nguyên) |
| Failures | LLM API inline | LLM-structured column |
| Evaluation | evaluate_retriever.py | Gymnasium env |
| Môi trường | conda `unsloth_telco` | uv `.venv` (python 3.12) |

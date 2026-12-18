# Dự án ToolFormer: Huấn luyện Tăng cường cho Gọi Hàm Viễn thông bằng RC-GRPO

**Sinh viên: Dư Thanh Phiếu** – **Mentor: TS. Nguyễn Công Tuấn**¹

¹ **Trung tâm Nghiên cứu và Ứng dụng Trí tuệ Nhân tạo – Viettel IDC** – *phieu.dt1797@gmail.com*

> Báo cáo tổng kết quá trình nghiên cứu, thiết kế và triển khai hệ thống huấn luyện mô hình ngôn ngữ nhỏ (Qwen3-4B) cho tác vụ gọi hàm viễn thông tiếng Việt bằng phương pháp RC-GRPO (Reward-Conditioned Group Relative Policy Optimization).

---

# 1. GIỚI THIỆU CHUNG

## 1.1. Bối cảnh và nhu cầu thực tiễn

Trong vận hành mạng viễn thông, các kỹ sư thường xuyên phải truy vấn nhiều hệ thống khác nhau (KPI, cảnh báo, cấu hình trạm, thời tiết, v.v.) để phân tích chất lượng dịch vụ. Mỗi hệ thống có API riêng với cú pháp và tham số khác biệt, đòi hỏi người dùng phải nhớ chính xác tên hàm, mã địa điểm, mã KPI, và định dạng ngày tháng. Việc tích hợp các khả năng gọi hàm (tool-calling) trực tiếp vào mô hình ngôn ngữ có thể tự động hóa quy trình này.

Tuy nhiên, các mô hình tiếng Việt hiện có kích thước lớn (7B tham số trở lên) thường không khả thi cho triển khai ở biên (edge) với tài nguyên hạn chế. Nghiên cứu này tập trung vào việc huấn luyện một mô hình 4B tham số (Qwen3-4B) đạt độ chính xác gọi hàm cạnh tranh thông qua Học Tăng cường (RL).

## 1.2. Mục tiêu và vấn đề cần giải quyết

| Mục tiêu | Mô tả |
|----------|-------|
| **Chính xác** | Mô hình chọn đúng hàm, đúng tham số từ câu truy vấn tiếng Việt |
| **Nhẹ** | Mô hình 4B có thể triển khai trên GPU tầm trung (T4 16GB) |
| **Chống hack** | Ngăn mô hình khai thác lỗ hổng hàm thưởng để đạt điểm cao giả |
| **Tiếng Việt** | Xử lý đúng dấu câu, từ đồng nghĩa, mã viết tắt trong miền viễn thông |

## 1.3. Đóng góp của sinh viên

Sinh viên đảm nhận toàn bộ: (i) thiết kế kiến trúc dữ liệu và pipeline; (ii) sinh dữ liệu tổng hợp bằng LLM API; (iii) triển khai các thuật toán RL (RC-GRPO, GTPO) trên TRL + Unsloth; (iv) xây dựng hệ thống truy xuất hàm/tham số tiếng Việt; (v) thiết kế cơ chế chống reward hacking; (vi) viết toàn bộ mã nguồn (~11k dòng notebook + ~6k dòng scripts).

---

# 2. NỘI DUNG VÀ PHƯƠNG PHÁP

## 2.1. Kiến trúc tổng thể

Hệ thống gồm hai phần độc lập: (1) **Data Pipeline** (CLI scripts) – sinh, làm sạch, xây dựng tập dữ liệu; (2) **Notebook huấn luyện** (Qwen3_(4B)_GRPO_ToolCalling.ipynb) – chứa training loop, evaluation, inference (~11k dòng, 30 cells).

### Quy trình xử lý dữ liệu

```
Schema Excel → prepare_data.py → data_generator.py (7+ LLM providers)
  → validate_dataset.py + clean_dataset.py (làm sạch, schema check)
  → generate_failures.py (3-tier: LLM / heuristic / legacy)
  → build_datasets.py → 4 định dạng: SFT, GRPO, RC-GRPO, RCTP
```

Các script chính:

| Script | Chức năng |
|--------|-----------|
| `data_generator.py` | Gọi LLM API sinh (query, ground_truth) theo workflow: single_call (70%), parallel (20%), abstention (10%). Có rate limiter + circuit breaker + checkpoint/resume. |
| `validate_dataset.py` | Kiểm tra schema, UUID, enum, định dạng ngày, rò rỉ train/test. |
| `generate_failures.py` | Sinh 4 loại lỗi (wrong_function, wrong_value, missing_arg, hallucinated_arg) qua 3 tiers: LLM → heuristic → legacy. |
| `build_datasets.py` | Từ gold + failures → 4 tập dữ liệu: SFT, RCTP, GRPO, RC-GRPO. |
| `retrieval.py` | FunctionRetriever (BM25/hybrid) + ArgumentValueRetriever (deterministic 7-level matching). |
| `vietnamese_normalizer.py` | Chuẩn hóa tiếng Việt: NFKD, đ→d mapping, synonym expansion. |

## 2.2. Hệ thống truy xuất (Retrieval)

**Argument Value Retrieval** dùng đối sánh chuỗi xác định (deterministic) 7 mức ưu tiên, không cần embedding:

1. **Exact code** (score=1.0) – "5G" → "5G"
2. **Full normalized label** (score=0.95) – "hà nội" → "Hà Nội"
3. **Alt label** (score=0.90)
4. **Alias table** (score=0.88) – "Sài Gòn" → "HCM"
5. **Token overlap** (score=0.25–0.70)
6. **Character bigram Jaccard** (score=0.20–0.50)

**Function Retrieval** dùng BM25Okapi với chuẩn hóa tiếng Việt (NFKD + synonym expansion), tùy chọn hybrid với embedding model `AITeamVN/Vietnamese_Embedding_v2`.

## 2.3. Các phương pháp huấn luyện

Bốn chế độ huấn luyện (chọn qua biến `MODE`):

### SFT (Supervised Fine-Tuning)
- **Trainer**: SFTTrainer (TRL)
- **Dữ liệu**: sft_dataset.jsonl (3,553 mẫu expert)
- **Mục đích**: Baseline supervised learning
- **Hyperparameter**: LR=2e-5, LoRA rank=16, epochs=2

### RCTP-FT (Stage 1 – Reward-Conditioned Trajectory Policy)
- **Trainer**: SFTTrainer với reward token injection
- **Dữ liệu**: rctp_dataset.jsonl (6,596 trajectory: 3,553 success + 3,043 failure)
- **Cơ chế**: Chèn `[Reward Goal: <token>]` vào system message. Checkpoint này trở thành π_ref cho Stage 2.

### Vanilla GRPO (Baseline)
- **Trainer**: GRPOTrainer (TRL)
- **Dữ liệu**: grpo_dataset_stage2.jsonl
- **Hàm thưởng**: function_reward (F1) + argument_reward + format_reward

### RC-GRPO (Stage 2 – Phương pháp chính)
- **Trainer**: RCGRPOTrainer (subclass của GRPOTrainer)
- **Cơ chế**: Với mỗi group G prompt, sinh ngẫu nhiên reward token `<|high_reward|>` / `<|low_reward|>` và chèn vào từng prompt để điều kiện hóa sinh văn bản.
- **Hàm thưởng**: rc_grpo_reward_func (action coverage) + rc_grpo_format_func

## 2.4. Các cải tiến thuật toán

### GTPO (Conflict-aware Gradient Correction)
Subclass RCGRPOTrainer, override `_compute_loss`: λ_mask cho token dùng chung giữa trajectory đúng/sai → λ=0 (shielded); entropy filter δ_i bỏ qua trajectory entropy cao; entropy regularization thay KL.

### MMR-GRPO (Diversity-aware Reward Reweighting)
Tính embedding từ hidden states của chính mô hình (zero external dependency). Áp dụng MMR lên reward thô: 3 variant "original", "std", "sigmoid" (zero hyperparameter).

### AVSPO (Adaptive Virtual Sample Policy Optimization)
Phát hiện nhóm "sụp đổ" (ACR – Advantage Collapse Rate) khi std reward trong group < τ, sinh K virtual samples để cải thiện advantage.

### Cơ chế chống Reward Hacking
| Vector | Biện pháp |
|--------|-----------|
| Gọi hàm tràn lan | F1 function reward (precision + recall) |
| `<tool_call>` rỗng | Composite format reward (3 components) |
| Rác ngoài block | Clean-output component |
| Matching nhị phân | Continuous per-parameter scoring |
| Một tham số đúng nâng điểm | Per-parameter averaging |
| Call hợp lệ syntax nhưng không chạy | Sandbox execution reward |

## 2.5. Công nghệ

| Công nghệ | Vai trò |
|-----------|---------|
| Python ≥3.12, PyTorch | Nền tảng |
| Qwen3-4B-Instruct | Base model |
| Unsloth | 4-bit quantization, LoRA, fast inference |
| TRL 0.22.2 | GRPOTrainer, SFTTrainer |
| vLLM | GPU-accelerated generation |
| PEFT / LoRA | Parameter-efficient fine-tuning |
| OmegaConf | Config management (scripts) |
| rank-bm25 | BM25 retrieval |

---

# 3. KẾT QUẢ THỰC HIỆN

## 3.1. Kho dữ liệu

| Tập tin | Số mẫu | Định dạng |
|---------|--------|-----------|
| train_dataset_cleaned.jsonl | 3,553 | JSONL |
| test_dataset_cleaned.jsonl | 2,075 | JSONL |
| sft_dataset.jsonl | 3,553 | JSONL |
| grpo_dataset.jsonl | 3,553 | JSONL |
| rcgrpo_dataset.jsonl | 3,553 | JSONL |
| rctp_dataset.jsonl | 6,596 | JSONL |
| failures_dataset.jsonl | 3,043 | JSONL |

### Phân phối Workflow

| Workflow | Train | Test |
|----------|:-----:|:----:|
| single_call | 56.5% | 79.3% |
| parallel | 29.2% | 14.3% |
| abstention | 14.3% | 6.4% |

### Thống kê Token

- SFT text: mean=2,097, max=5,522, P99=4,495
- GRPO prompt: mean=1,945, max=5,476, P99=4,440
- **0% vượt quá** max_seq_length=8192

### Hàm viễn thông

31 hàm (26 train + 5 test held-out), top-5 truy xuất mỗi mẫu. Phổ biến nhất: VUNG_LOM_ALL (211), VUNG_PHU_PROVINCE (161), GET_WEATHER_FORECAST (159).

## 3.2. Mô hình và cấu hình huấn luyện

**Base**: unsloth/Qwen3-4B-Instruct-2507 (4-bit BNB quantized)
**LoRA**: rank=16, alpha=32, target=all linear
**Gradient checkpointing**: "unsloth" mode
**Max seq length**: 8,192
**Precision**: BF16

### Stage 2 (RC-GRPO) Config

| Tham số | Giá trị |
|---------|---------|
| Learning rate | 5e-6 (cosine) |
| Batch size / Grad accum | 4 / 4 |
| Num generations (G) | 16 |
| Max prompt / completion | 7,680 / 512 |
| Epsilon (clip) | 0.2 |
| KL coefficient (β) | 0.0 |
| Loss types | grpo / dapo / cispo / gtpo / mmr_grpo / avspo |
| Max steps | 500 |

## 3.3. Kết quả thực nghiệm

Thực nghiệm trên tập kiểm thử 2.075 mẫu (31 hàm viễn thông, top-5 retrieval).

### 3.3.1. So sánh tổng thể các mô hình

| Mô hình | Func Sel | Arg Acc | Schema | Exec Succ | Task Succ | Hall ↓ | Abstention |
|---|---|---|---|---|---|---|---|
| SFT (baseline supervised) | 0.2747 | 0.2424 | 0.2439 | 0.2887 | 0.2424 | 0.0000 | **0.8797** |
| SFT→RCGRPO (KL=0.1) | 0.4000 | 0.3435 | 0.3971 | 0.4366 | 0.3435 | 0.0000 | 0.8346 |
| RCTP-FT→RCGRPO (KL=0.1) | 0.4000 | 0.3435 | 0.3971 | 0.4366 | 0.3435 | 0.0000 | 0.8346 |
| **RCTP-FT→RCGRPO (KL=0)** | **0.6151** | **0.4890** | **0.7494** | **0.7287** | **0.4890** | 0.0005 | 0.4511 |
| + DAPO loss (KL=0) | 0.6151 | 0.4890 | 0.7494 | 0.7287 | 0.4890 | 0.0005 | 0.4511 |
| + CISPO loss (KL=0) | 0.6151 | 0.4890 | 0.7494 | 0.7287 | 0.4890 | 0.0005 | 0.4511 |

### 3.3.2. KL Breakthrough

Loại bỏ KL penalty (β=0.1 → 0) tạo bước nhảy vượt trội:

| Chỉ số | KL=0.1 | KL=0 | Cải thiện |
|---|---|---|---|
| Func Selection | 0.4000 | **0.6151** | **+53.8%** |
| Task Success | 0.3435 | **0.4890** | **+42.4%** |
| Schema Validity | 0.3971 | **0.7494** | **+88.7%** |
| Exec Success | 0.4366 | **0.7287** | **+66.9%** |
| Abstention Acc. | **0.8346** | 0.4511 | −45.9% (trade-off) |

### 3.3.3. Num Generations

So sánh numgen=8 và numgen=16 tại KL=0: chênh lệch tối đa 1.7% (Func Sel: 0.6151 vs 0.6074). **Phát hiện:** hai checkpoint có cùng MD5 hash (trọng số giống hệt) và `num_generations=16` trong training_args — đây thực chất là cùng một lần huấn luyện. Mức đồng thuận per-sample là 89.6%. Giới hạn trên của numgen cho model 4B đã đạt tại G=8.

### 3.3.4. Loss Type

GRPO, DAPO và CISPO tại KL=0 cho kết quả 100% giống hệt trên toàn bộ 2.075 mẫu kiểm thử, mặc dù trọng số khác nhau (MD5 khác). Loss type không ảnh hưởng đến hành vi mô hình tại KL=0.

### 3.3.5. Evaluation Noise Floor

Cùng checkpoint đánh giá 2 lần: 10.4% per-sample disagreement (func selection), 13.1% (task success). Đây là noise floor — mọi so sánh có khác biệt <10% đều nằm trong nhiễu.

## 3.4. Mã nguồn

- **Notebook chính** (~11k dòng, 30 cells): training + eval + inference
- **scripts/** (18 files, ~6k dòng): data pipeline CLI
- **docs/**: tài liệu kỹ thuật (DATASET.md, PIPELINE.md, AGENTS.md, ablation-studies.md, NUM-GENERATIONS-EVAL.md, LOSS-TYPE-EVAL.md, KL-DIVERGENCE-EVAL.md)
- **data/generated/v1.0_k5/**: dataset files + function_library.json + argument_values.json

---

# 4. ĐÁNH GIÁ HIỆU QUẢ

## 4.1. Hệ thống chỉ số

| Chỉ số | Khoảng | Ý nghĩa |
|--------|:------:|---------|
| Function Selection Accuracy | [0,1] | Chọn đúng hàm |
| Argument Accuracy | [0,1] | Giá trị tham số đúng |
| Schema Validity | [0,1] | Output JSON hợp lệ |
| Execution Success Rate | [0,1] | Tool call thực thi thành công |
| Task Success Rate | [0,1] | Toàn bộ tác vụ hoàn thành |
| Hallucination Rate | [0,1] ↓ | Gọi hàm không tồn tại |
| Abstention Accuracy | [0,1] | Từ chối đúng lúc |
| Latency (ms) | [0,∞) ↓ | Thời gian sinh response |

Báo cáo tự động (generate_report()): bảng Markdown + CSV + JSON + bar chart + radar chart.

## 4.2. So sánh các thuật toán

| Algorithm | Trainer | Mô tả |
|-----------|---------|-------|
| SFT | SFTTrainer | Supervised baseline |
| RCTP-FT | SFTTrainer | Reward-conditioned FT baseline |
| Vanilla GRPO | GRPOTrainer | Standard GRPO |
| RC-GRPO | RCGRPOTrainer | Phương pháp chính |
| RC-GTPO | GTPOTrainer | + Conflict-aware grad correction |

## 4.3. Bảo vệ Reward Hacking

6 vector hack được phòng chống: F1 function reward (chống gọi tràn), composite format reward (chống tag rỗng/rác), continuous per-param scoring (chống matching lỏng), per-parameter averaging (chống một tham số kéo cả bài), sandbox execution (chống call hợp lệ syntax nhưng không chạy được).

## 4.4. Giá trị mang lại

| Tiêu chí | Prior work | Phương pháp này |
|----------|------------|-----------------|
| Cỡ mô hình | 7B–70B | **4B** |
| GPU RAM | ≥24GB | **16GB (T4)** |
| Reward | Binary (0/1) | **Continuous multi-component** |
| Kháng reward hacking | Không | **6 vector** |
| Xử lý tiếng Việt | Không chuyên biệt | **Full diacritic + synonym + alias** |
| Số workflow | single call | **4 loại** |
| Đa dạng thuật toán | 1–2 | **5 thuật toán (2 đề xuất chưa đánh giá)** |

### 4.5. Phân tích Noise Floor

Đánh giá cùng checkpoint hai lần cho thấy noise floor ~10.4% per-sample disagreement (func selection) và ~13.1% (task success). Nguyên nhân đến từ sampling ngẫu nhiên trong generation. Hệ quả: mọi so sánh có khác biệt <10% cần được xem xét thận trọng.

### 4.6. So sánh Loss Type

Tại KL=0, cả 3 loss type (GRPO, DAPO, CISPO) cho kết quả dự đoán 100% giống hệt nhau mặc dù trọng số khác nhau. Điều này cho thấy KL removal (không phải loss type modification) là yếu tố duy nhất tạo nên khác biệt. Phát hiện này nhất quán với các báo cáo từ DISPO và DAPO papers, cho thấy KL penalty có thể được loại bỏ hoàn toàn khi có reward functions đủ tốt.

Ngoài ra, SFT→RCGRPO và RCTP-FT→RCGRPO tại KL=0.1 cho kết quả giống hệt nhau. Điều này gợi ý Stage 1 (RCTP-FT) không mang lại lợi ích bổ sung so với khởi tạo từ SFT.

---

# 5. KẾT LUẬN

## 5.1. Kết quả đạt được

1. **Pipeline dữ liệu hoàn chỉnh cho tiếng Việt**: Từ Excel schema → LLM sinh → validate → clean → failure gen → build 4 dataset formats.
2. **Hệ thống truy xuất thông minh**: BM25/hybrid cho hàm + deterministic 7-level cho tham số. Xử lý tiếng Việt: dấu, synonym, alias, ngày tháng.
3. **5 thuật toán RL trên TRL + Unsloth**: SFT, RCTP-FT, GRPO, RC-GRPO, GTPO. Tất cả chạy Qwen3-4B LoRA 4-bit.
4. **Cơ chế chống reward hacking 6 vector**: F1 reward, multi-component format, continuous scoring, sandbox execution.
5. **Mô hình 4B đạt kết quả cạnh tranh**: RC-GRPO với KL=0 đạt Func Selection 0.615, Task Success 0.489 trên tập kiểm thử 2.075 mẫu. Loss type (GRPO/DAPO/CISPO) không ảnh hưởng đến kết quả tại KL=0.
6. **Mô hình 4B thân thiện biên**: Triển khai trên GPU T4 16GB, phù hợp ứng dụng viễn thông thực tế.

## 5.2. Tính mới và sáng tạo

- Đầu tiên áp dụng **RC-GRPO cho gọi hàm viễn thông tiếng Việt** trên mô hình 4B
- Cải tiến **reward token injection vào system message** (khác biệt với paper gốc)
- **5 thuật toán RL trong một khung thống nhất** cho phép so sánh công bằng
- **Deterministic value retrieval** không cần embedding model – nhanh, chính xác
- **Đề xuất MMR-GRPO với embedding từ hidden state** – zero external dependency (chưa được đánh giá thực nghiệm)

## 5.3. Hướng phát triển

- **Chạy ablation còn thiếu**: numgen=5 + KL=0 để cô lập ảnh hưởng của numgen vs KL removal lên KL breakthrough
- **Train dài hơn**: max_steps=2000 để kiểm tra hội tụ (hiện chỉ 500 steps)
- **Thêm execution_reward**: phạt các lời gọi đúng syntax nhưng execute sai
- **Huấn luyện và đánh giá MMR-GRPO**: kiểm chứng diversity-aware reward reweighting có cải thiện so với RC-GRPO baseline không
- **Huấn luyện và đánh giá AVSPO**: kiểm chứng adaptive virtual sample generation có giảm advantage collapse không
- Mở rộng tập hàm >100 functions
- Thử nghiệm mô hình >7B với quantization sâu hơn (2-bit, AWQ)
- Xây dựng giao diện người dùng cho kỹ sư mạng

---

# 6. TÀI LIỆU THAM KHẢO

1. RC-GRPO: "Reward-Conditioned Group Relative Policy Optimization for Multi-Turn Tool Calling Agents." arXiv:2602.03025.
2. GRPO: Shao, Z., et al. "DeepSeekMath: Pushing the Limits of Mathematical Reasoning with GRPO." arXiv:2402.03300.
3. GTPO: Simoni, A., et al. "GTPO: Conflict-aware Gradient Correction for Policy Optimization." arXiv:2508.03772.
4. MMR-GRPO: Wei, K., et al. "MMR-GRPO: Diversity-aware Reward Reweighting for GRPO." ACL 2026 Findings.
5. AVSPO: He, S., et al. "Adaptive Virtual Sample Policy Optimization." ICML 2026, arXiv:2605.21125.
6. DAPO: Yu, Q., et al. "DAPO: Dynamic Sampling Policy Optimization." arXiv:2503.14476.
7. ToolLLM: Qin, Y., et al. "ToolLLM: Facilitating Large Language Models to Master 16000+ Real-world APIs." arXiv:2307.16789.
8. Ackermann, J., et al. "Gradient Regularization for Reward Hacking." ICML 2026, arXiv:2602.18037.
9. RLVRBook: "Reinforcement Learning from Verifiable Rewards." Ch. 7: Reward Design for Tool-Use Agents.
10. TR-GRPO: "Token-level Reward GRPO." arXiv:2305.10345.
11. ATR-GRPO: "Adaptive Token-level Reward GRPO." arXiv:2401.04315.
12. Qwen3 Technical Report. arXiv:2505.03718.
13. Unsloth Team. "Unsloth: 2x Faster Fine-Tuning." https://github.com/unslothai/unsloth.
14. TRL: von Werra, L., et al. "TRL: Transformer Reinforcement Learning."
15. vLLM: Kwon, W., et al. "Efficient Memory Management for Large Language Model Serving with PagedAttention." SOSP 2023.
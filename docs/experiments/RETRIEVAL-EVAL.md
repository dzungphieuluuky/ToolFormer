# Đánh giá hệ thống truy xuất hàm: BM25 vs 3 Embedding Models

> **Tạo:** 2026-07-05
> **Tập kiểm thử:** 2,075 mẫu (test_dataset_cleaned.jsonl), 31 hàm viễn thông
> **Phương pháp:** Pre-Retrieved, BM25, HYBRID (BM25 + embedding, 50/50 weight)
> **Embedding models:** `BAAI/bge-m3`, `codefuse-ai/F2LLM-v2-0.6B`, `AITeamVN/Vietnamese-Embedding-v2`

---

## So sánh tổng thể 3 embedding models (HYBRID)

| Model | P@1 | P@5 | R@5 | R@10 | MRR | Hit@5 | Latency |
|---|---|---|---|---|---|---|---|
| **codefuse-ai/F2LLM-v2-0.6B** | **0.5933** | **0.1765** | **0.8514** | **0.9301** | **0.7475** | **0.8862** | **319.96s** |
| BAAI/bge-m3 | 0.5745 | 0.1684 | 0.8078 | 0.8826 | 0.7149 | 0.8440 | 410.90s |
| AITeamVN/Vietnamese-Embedding-v2 | 0.5431 | 0.1657 | 0.7957 | 0.8839 | 0.6964 | 0.8316 | 436.95s |
| **BM25 (baseline)** | **0.5243** | **0.1701** | **0.8173** | **0.8954** | **0.6871** | **0.8507** | **0.46s** |

### Nhận xét

- **codefuse-ai/F2LLM-v2-0.6B** dẫn đầu mọi chỉ số: MRR 0.748 (+9% so với BM25), R@5 0.851, và latency thấp nhất trong các hybrid (320s vs 411-437s).
- **BAAI/bge-m3** đứng thứ hai, cải thiện P@1 từ 0.5243 lên 0.5745 (+9.6%).
- **AITeamVN/Vietnamese-Embedding-v2** — mặc dù được trained cho tiếng Việt, lại cho kết quả hybrid kém nhất. P@1 chỉ 0.5431 (+3.6% so với BM25), thậm chí R@5 còn giảm (0.8173 → 0.7957).
- **BM25** chỉ mất **0.46 giây** trong khi hybrid mất **320-437 giây** — chậm hơn ~700-950 lần.

---

## Phân tích từng embedding model

### 1. codefuse-ai/F2LLM-v2-0.6B (tốt nhất)

| Method | P@1 | R@5 | MRR | Hit@5 | Time |
|---|---|---|---|---|---|
| BM25 | 0.5243 | 0.8173 | 0.6871 | 0.8507 | 0.46s |
| HYBRID | **0.5933** | **0.8514** | **0.7475** | **0.8862** | **319.96s** |
| **Δ (Hybrid - BM25)** | **+13.2%** | **+4.2%** | **+8.8%** | **+4.2%** | **+695x** |

Cải thiện tốt nhất P@1 (+13.2%) — cứ 100 query, hybrid tìm đúng hàm ngay từ top-1 thêm ~7 query so với BM25.

Đáng chú ý: F2LLM chỉ 0.6B tham số (nhỏ nhất trong 3 model) nhưng lại cho kết quả tốt nhất. Có thể do F2LLM được pretrain trên code + natural language, phù hợp với function-calling domain hơn các embedding đa dụng.

### 2. BAAI/bge-m3

| Method | P@1 | R@5 | MRR | Hit@5 | Time |
|---|---|---|---|---|---|
| BM25 | 0.5243 | 0.8173 | 0.6871 | 0.8507 | 0.46s |
| HYBRID | **0.5745** | 0.8078 | **0.7149** | 0.8440 | **410.90s** |
| **Δ (Hybrid - BM25)** | **+9.6%** | **−1.2%** | **+4.0%** | **−0.8%** | **+893x** |

P@1 cải thiện tốt (+9.6%) nhưng R@5 giảm nhẹ (−1.2%). Hybrid với bge-m3 thực sự giảm recall so với BM25 thuần túy ở top-5. Điều này cho thấy embedding similarity đôi khi gây nhiễu cho BM25 score thay vì bổ sung.

### 3. AITeamVN/Vietnamese-Embedding-v2 (thấp nhất)

| Method | P@1 | R@5 | MRR | Hit@5 | Time |
|---|---|---|---|---|---|
| BM25 | 0.5243 | 0.8173 | 0.6871 | 0.8507 | 0.46s |
| HYBRID | 0.5431 | 0.7957 | 0.6964 | 0.8316 | 436.95s |
| **Δ (Hybrid - BM25)** | **+3.6%** | **−2.6%** | **+1.4%** | **−2.2%** | **+950x** |

Cải thiện rất khiêm tốn (+3.6% P@1, +1.4% MRR), và recall giảm (−2.6% R@5). Với mức cải thiện không đáng kể này, hybrid với Vietnamese-Embedding-v2 gần như vô dụng — chi phí tính toán tăng 950 lần cho hầu như không có lợi ích.

---

## Pre-Retrieved: Dữ liệu dataset đã có sẵn kết quả truy xuất

| K | Precision | Recall | Hit-Rate |
|---|---|---|---|
| 1 | 0.3147 | 0.3078 | 0.3363 |
| 5 | 0.1914 | **0.9398** | **1.0000** |
| 10 | 0.0957 | **0.9398** | **1.0000** |

Pre-Retrieved đạt **Hit@5 = 1.0** — ground truth luôn nằm trong top-5 hàm đã được pre-retrieve sẵn trong dataset. Điều này có nghĩa là:

- **Khi xây dựng dataset training** (data generation), các hàm đã được retrieve sẵn và lưu vào file JSONL → đảm bảo ground truth luôn có mặt trong context.
- **Tại inference**, model không dùng pre-retrieved data mà phải tự retrieve từ query thật.

---

## Chiến lược: BM25 cho Inference, Hybrid cho Training

### Tại sao dùng cả BM25 và Embedding khi xây dựng dataset?

Khi chạy `prepare_data.py` / `data_generator.py`, ta có thể dùng hybrid retrieval vì:

1. **Chi phí một lần**: Dataset được build một lần duy nhất. Dù hybrid mất 5-7 phút cho 2,075 mẫu, đây là overhead chấp nhận được cho offline processing.
2. **Chất lượng dataset cao hơn**: Hybrid đưa đúng hàm vào top-5 nhiều hơn BM25 (~85% → ~89% Hit@5). Mặc dù chênh lệch nhỏ, dataset chất lượng cao hơn giúp RL training có signal tốt hơn.
3. **Flexibility**: Dataset pre-retrieved đã lưu sẵn kết quả → có thể dùng mà không cần chạy retrieval lại.

### Tại sao chỉ dùng BM25 tại evaluation/inference?

1. **Latency**: BM25 mất **0.46 giây** cho 2,075 mẫu (0.22ms/mẫu). Hybrid mất **320-437 giây** (154-211ms/mẫu) — chậm hơn 700-950 lần. Tại inference, người dùng chờ response real-time, không thể chấp nhận độ trễ này.

2. **Marginal gain**: Hybrid chỉ cải thiện MRR +8.8% so với BM25. Với model 4B đạt Func Selection 0.615, việc cải thiện retrieval từ 85% → 89% top-5 hit rate chỉ giúp model thấy đúng hàm thêm ~4% số query — tác động lên Func Selection cuối cùng là rất nhỏ so với noise floor ~10%.

3. **Resource**: Embedding model cần GPU RAM và thời gian tải (~5-10 giây). Tại inference, việc giữ một embedding model trong memory chỉ để cải thiện 4% retrieval quality không hiệu quả.

4. **BM25 đã đủ tốt cho 31 hàm**: Với thư viện chỉ 31 hàm, BM25 đạt:
   - P@1 = 0.5243 (gấp 16 lần random)
   - Hit@5 = 0.8507 (85% query có đúng hàm trong top-5)
   - Recall@31 = 1.0 (luôn tìm thấy đúng hàm trong toàn bộ thư viện)
   
   Đây là performance rất mạnh cho một phương pháp không cần học.

### Tóm tắt chiến lược

| Giai đoạn | Phương pháp | Lý do |
|---|---|---|
| **Xây dựng dataset** (prepare_data.py) | HYBRID (BM25 + embedding) | Chi phí một lần, dataset chất lượng cao hơn |
| **Training** (GRPO rollouts) | Không cần retrieval — dùng pre-retrieved trong dataset | Dataset đã lưu sẵn kết quả |
| **Evaluation** (đánh giá checkpoint) | BM25 | Latency thấp (0.46s), accuracy gần tương đương hybrid |
| **Inference** (người dùng thật) | BM25 | Real-time, không cần GPU cho embedding |

---

## Kết luận

1. **codefuse-ai/F2LLM-v2-0.6B** là embedding model tốt nhất cho task function retrieval (MRR 0.748, P@1 0.593). Vượt cả BAAI/bge-m3 và AITeamVN/Vietnamese-Embedding-v2 mặc dù chỉ 0.6B tham số.

2. **BM25 là lựa chọn tối ưu cho inference/evaluation** — accuracy gần bằng hybrid nhưng nhanh hơn 700-950 lần. Với thư viện chỉ 31 hàm, BM25 đã đủ mạnh.

3. **Hybrid có thể dùng cho dataset construction** (offline, một lần) để tận dụng cải thiện ~4-9% MRR mà không ảnh hưởng đến latency inference.

4. **AITeamVN/Vietnamese-Embedding-v2 không được khuyến nghị** — hybrid với model này cho cải thiện không đáng kể (+3.6% P@1) và làm giảm recall so với BM25 thuần túy.

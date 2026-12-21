# 🍎 Trợ Lý AI Tư Vấn iPhone (Hybrid RAG + Google Gemini & Streamlit)

Trợ lý hội thoại thông minh tư vấn chọn mua **iPhone chính hãng tại Việt Nam**, thực hiện bởi **Nhóm 11 – Lớp 75DCTT23**. Hệ thống áp dụng kiến trúc **Hybrid RAG (Retrieval-Augmented Generation)** giúp tư vấn đúng ngân sách, sát nhu cầu sử dụng, hạn chế bịa đặt giá/thông số và tự động gợi ý phụ kiện tương thích mua kèm (tùy chọn).

> **Link Demo trực tuyến:** *(Dán đường link `https://....streamlit.app` của nhóm vào đây sau khi deploy)*

---

## ✨ Tính năng chính

- **Kho dữ liệu 30 phiên bản iPhone (`produtos.json`):** Đầy đủ từ **iPhone SE 3 (2022)** đến **iPhone 16 Pro Max**, kèm giá bán VNĐ, cấu hình chi tiết, màu sắc, tồn kho và danh mục phụ kiện tương thích (`phu_kien_goi_y`).
- **Truy xuất Hybrid Search v2:** Kết hợp tìm kiếm ngữ nghĩa Vector (`gemini-embedding-001` + Cosine Similarity trên NumPy) với bộ lọc ràng buộc khoảng giá tự động bằng Regex và cộng điểm khớp tên máy, dung lượng (`64GB`–`512GB`), thông số đặc trưng (`120Hz`, `zoom quang 5x`, `4K 120fps`, `USB-C`...).
- **Giao diện Streamlit trực quan (`app.py`):**
  - Thanh **Bộ Lọc Tư Vấn (Sidebar)** kéo chọn ngân sách (`9 – 40 triệu VNĐ`) và lọc theo 4 nhóm nhu cầu.
  - 4 nút câu hỏi gợi ý mẫu giúp kiểm thử nhanh chỉ với 1 lần nhấn.
  - Khung mở rộng xem trực tiếp **Top-4 mẫu máy Hybrid RAG vừa truy xuất** dưới mỗi câu trả lời.
  - Gợi ý bán chéo phụ kiện tương thích đúng chuẩn từng đời máy (Lightning cho đời 12–14/SE 3; USB-C và ốp Camera Control cho đời 15–16).
- **Ổn định khi Demo:** Tự động thử lại và chuyển phương án dự phòng khi API Google Gemini gặp lỗi quá tải tạm thời (`503` / `429`).

---

## 📊 Kết quả đánh giá định lượng (60 kịch bản QA)

Hệ thống được kiểm thử tự động trên bộ **60 câu hỏi QA (`qa_dataset.json`)**, chia đều 15 câu cho mỗi nhóm nhu cầu (*Chụp ảnh & Quay phim, Chơi game hiệu năng cao, Thời lượng pin bền bỉ, Phân khúc tiết kiệm / phổ thông*):

| Chỉ số đánh giá | Bản gốc Baseline (`evaluate.py`) | Hybrid Search v2 (`evaluate_v2.py`) | Thay đổi | Mục tiêu |
| :--- | :---: | :---: | :---: | :---: |
| **Precision@3** | 81.11% | **94.17%** | **+13.06%** | ≥ 85% (Vượt chuẩn) |
| **Faithfulness** | 93.33% | **93.33%** | +0.00% | ≥ 95% (56/60 câu) |
| **Latency trung bình** | 1.02 giây | **1.08 giây** | +0.06 giây | ≤ 2.0 giây (Vượt chuẩn) |
| **Success Rate** | 93.33% | **93.33%** | +0.00% | Theo dõi thêm |

---

## 🗂️ Cấu trúc thư mục

```text
├── app.py                        # Ứng dụng chính Streamlit (Hybrid RAG + Sidebar UI)
├── produtos.json                 # Kho dữ liệu 30 phiên bản iPhone & phụ kiện gợi ý
├── qa_dataset.json               # Bộ 60 câu hỏi kiểm thử QA theo 4 nhóm nhu cầu
├── evaluate.py                   # Script đánh giá bản gốc (Baseline - Vector thuần)
├── evaluate_v2.py                # Script đánh giá bản cải tiến (Hybrid Search v2)
├── evaluation_results.json       # Kết quả chạy kiểm thử Baseline
├── evaluation_results_v2.json    # Kết quả chạy kiểm thử Hybrid Search v2
├── requirements.txt              # Danh sách thư viện Python cần cài đặt
├── .env.example                  # Mẫu cấu hình biến môi trường
└── README.md                     # Tài liệu giới thiệu dự án
```

---

## ⚙️ Cài đặt và chạy trên máy cục bộ

```powershell
# 1. Tạo và kích hoạt môi trường ảo
python -m venv venv
.\venv\Scripts\Activate.ps1

# 2. Cài đặt thư viện
pip install -r requirements.txt

# 3. Tạo tệp .env từ .env.example và điền API Key của bạn
# GEMINI_API_KEY="AIzaSy..."

# 4. Khởi chạy giao diện web
streamlit run app.py
```

Để chạy lại kịch bản chấm điểm tự động:

```powershell
python evaluate.py      # Đánh giá Baseline
python evaluate_v2.py   # Đánh giá Hybrid Search v2 và đối chiếu Trước vs Sau
```

---

## ☁️ Triển khai lên Streamlit Community Cloud

1. Đăng nhập [share.streamlit.io](https://share.streamlit.io) bằng GitHub và chọn repo `thuthuy09206-netizen/iphone-rag-chatbot-`.
2. Chọn nhánh `main` và tệp chính `app.py`.
3. Vào **Advanced settings... → Secrets** và dán:

   ```toml
   GEMINI_API_KEY = "AIzaSy..."
   ```

4. Bấm **Deploy!** để nhận đường link công khai.

---

## 🙏 Nguồn tham khảo

Dự án được kế thừa khung mã nguồn khởi tạo ban đầu từ repository mã nguồn mở [`Edu24aa/ecommerce-rag-chatbot`](https://github.com/Edu24aa/ecommerce-rag-chatbot), sau đó được Nhóm 11 thiết kế lại toàn bộ kho dữ liệu tiếng Việt, thuật toán Hybrid Search v2, bộ kiểm thử 60 câu QA, cơ chế xử lý lỗi API và giao diện Streamlit phục vụ đồ án môn học.

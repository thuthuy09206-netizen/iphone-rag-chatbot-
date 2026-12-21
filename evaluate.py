import argparse
import json
import os
import re
import time
import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise ValueError("Không tìm thấy GEMINI_API_KEY trong tệp .env!")

client = genai.Client(api_key=API_KEY)

EMBED_MODEL = "gemini-embedding-001"
GEN_MODEL = "gemini-3.5-flash-lite"


def build_product_text(p: dict) -> str:
    """Chuyển thông tin sản phẩm JSON thành đoạn văn bản giàu ngữ nghĩa để nhúng Vector."""
    nhu_cau = ", ".join(p.get("nhom_nhu_cau", []))
    phu_kien = ", ".join(p.get("phu_kien_goi_y", []))
    return (
        f"Tên sản phẩm: {p['ten_san_pham']}. "
        f"Phân khúc: {p['phan_khuc']}. "
        f"Giá bán: {p['gia_ban_vnd']:,} VNĐ. "
        f"Nhóm nhu cầu: {nhu_cau}. "
        f"Màn hình: {p['man_hinh']}. "
        f"Chip xử lý: {p['chip']}. "
        f"Camera: {p['camera']}. "
        f"Pin và sạc: {p['pin']}. "
        f"Mô tả: {p['mo_ta']}. "
        f"Phụ kiện gợi ý mua kèm: {phu_kien}."
    )


def get_embeddings_batch(texts: list[str]) -> np.ndarray:
    """Nhúng danh sách văn bản thành ma trận vector chuẩn hóa L2."""
    response = client.models.embed_content(
        model=EMBED_MODEL,
        contents=texts,
    )
    vectors = np.array([e.values for e in response.embeddings], dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


def format_price_dots(price: int) -> str:
    return f"{price:,}".replace(",", ".")


def check_faithfulness(answer: str, top4_products: list[dict]) -> tuple[bool, str]:
    """
    Kiểm tra tính trung thực (Faithfulness):
    1. Mọi mức giá VNĐ (dạng xx.xxx.000) xuất hiện trong câu trả lời phải khớp đúng với giá của Top-4 sản phẩm truy xuất.
    2. Câu trả lời phải nhắc tới ít nhất 1 tên dòng máy có trong Top-4 sản phẩm.
    """
    allowed_prices = {format_price_dots(p["gia_ban_vnd"]) for p in top4_products}
    allowed_prices_comma = {f"{p['gia_ban_vnd']:,}" for p in top4_products}
    all_valid_prices = allowed_prices | allowed_prices_comma

    # Tìm tất cả chuỗi giá tiền dạng 9.490.000 hoặc 29,490,000
    cited_prices = re.findall(r"\b\d{1,2}[.,]\d{3}[.,]000\b", answer)
    for cp in cited_prices:
        if cp not in all_valid_prices:
            return False, f"Sai lệch giá: {cp} không nằm trong Top-4 ({sorted(allowed_prices)})"

    # Kiểm tra có nhắc tên sản phẩm trong Top-4 không
    answer_lower = answer.lower()
    mentioned = any(
        p["ten_san_pham"].lower().replace(" (2022)", "") in answer_lower
        or " ".join(p["ten_san_pham"].split()[:3]).lower() in answer_lower
        for p in top4_products
    )
    if not mentioned:
        return False, "Không đề cập rõ tên mẫu máy trong danh sách truy xuất"

    return True, "Trung thực 100% với dữ liệu gốc"


def generate_rag_answer(question: str, top4_products: list[dict]) -> str:
    """Sinh câu trả lời tư vấn từ Top-4 sản phẩm đã truy xuất."""
    context_lines = []
    for idx, p in enumerate(top4_products, 1):
        price_str = format_price_dots(p["gia_ban_vnd"])
        accessories = ", ".join(p.get("phu_kien_goi_y", []))
        context_lines.append(
            f"{idx}. {p['ten_san_pham']} | Giá: {price_str} VNĐ | "
            f"Màn hình: {p['man_hinh']} | Chip: {p['chip']} | "
            f"Camera: {p['camera']} | Pin: {p['pin']} | "
            f"Phụ kiện gợi ý: {accessories}"
        )
    context_block = "\n".join(context_lines)

    system_instruction = (
        "Bạn là trợ lý AI tư vấn bán điện thoại Apple chính hãng tại Việt Nam. "
        "Chỉ sử dụng thông tin sản phẩm và giá bán VNĐ được cung cấp trong phần DỮ LIỆU KHO HÀNG dưới đây. "
        "Tuyệt đối không tự bịa thêm mẫu máy hoặc mức giá khác. "
        "Trả lời ngắn gọn, tự nhiên bằng tiếng Việt, nêu rõ tên máy, giá bán VNĐ, điểm mạnh phù hợp nhu cầu "
        "và gợi ý thêm 1–2 phụ kiện tương thích nếu phù hợp."
    )

    prompt = f"DỮ LIỆU KHO HÀNG (TOP-4 PHÙ HỢP):\n{context_block}\n\nCÂU HỎI KHÁCH HÀNG: {question}"

    response = client.models.generate_content(
        model=GEN_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.2,
        ),
    )
    return response.text.strip()


def main():
    parser = argparse.ArgumentParser(description="Đánh giá tự động Chatbot RAG trên tập 60 câu QA")
    parser.add_argument("--limit", type=int, default=60, help="Số lượng câu hỏi muốn chạy thử (mặc định: 60)")
    parser.add_argument("--delay", type=float, default=2.5, help="Thời gian nghỉ giữa các lần gọi API (giây)")
    args = parser.parse_args()

    with open("produtos.json", "r", encoding="utf-8") as f:
        products = json.load(f)

    with open("qa_dataset.json", "r", encoding="utf-8") as f:
        qa_items = json.load(f)[: args.limit]

    print(f"Đang nhúng vector cho {len(products)} sản phẩm từ produtos.json...")
    prod_texts = [build_product_text(p) for p in products]
    prod_vectors = get_embeddings_batch(prod_texts)

    print(f"Đang nhúng vector cho {len(qa_items)} câu hỏi kiểm thử từ qa_dataset.json...")
    q_texts = [item["cau_hoi"] for item in qa_items]
    q_vectors = get_embeddings_batch(q_texts)

    results = []
    precision_scores = []
    faithfulness_flags = []
    latencies = []
    success_flags = []

    print("\nBắt đầu chạy đánh giá từng kịch bản QA...\n")
    for idx, item in enumerate(qa_items):
        t0 = time.perf_counter()

        # 1. Truy xuất Top-4 bằng Cosine Similarity trên NumPy
        sims = np.dot(prod_vectors, q_vectors[idx])
        top4_idx = np.argsort(sims)[::-1][:4]
        top3_ids = [products[i]["id"] for i in top4_idx[:3]]
        top4_products = [products[i] for i in top4_idx]

        # Tính Precision@3 chuẩn hóa theo số lượng đáp án chuẩn (tối đa 3)
        expected_set = set(item["expected_ids"])
        hits_at_3 = sum(1 for pid in top3_ids if pid in expected_set)
        denom = min(3, len(expected_set))
        p_at_3 = hits_at_3 / denom if denom > 0 else 0.0

        # 2. Sinh phản hồi với Gemini
        try:
            answer = generate_rag_answer(item["cau_hoi"], top4_products)
            elapsed = time.perf_counter() - t0
            is_faithful, faith_note = check_faithfulness(answer, top4_products)
            is_success = len(answer) > 20 and is_faithful
        except Exception as exc:
            elapsed = time.perf_counter() - t0
            answer = f"ERROR: {exc}"
            is_faithful = False
            faith_note = str(exc)
            is_success = False

        precision_scores.append(p_at_3)
        faithfulness_flags.append(1.0 if is_faithful else 0.0)
        latencies.append(elapsed)
        success_flags.append(1.0 if is_success else 0.0)

        results.append({
            "id": item["id"],
            "nhom_nhu_cau": item["nhom_nhu_cau"],
            "cau_hoi": item["cau_hoi"],
            "expected_ids": item["expected_ids"],
            "retrieved_top3_ids": top3_ids,
            "precision_at_3": round(p_at_3 * 100, 2),
            "faithful": is_faithful,
            "faithfulness_note": faith_note,
            "latency_sec": round(elapsed, 2),
            "success": is_success,
            "answer": answer,
        })

        print(
            f"[{item['id']}] P@3: {p_at_3*100:5.1f}% | "
            f"Faithful: {'OK' if is_faithful else 'FAIL'} | "
            f"Latency: {elapsed:.2f}s"
        )

        if idx < len(qa_items) - 1:
            time.sleep(args.delay)

    summary = {
        "total_questions": len(qa_items),
        "precision_at_3_pct": round(float(np.mean(precision_scores)) * 100, 2),
        "faithfulness_pct": round(float(np.mean(faithfulness_flags)) * 100, 2),
        "avg_latency_sec": round(float(np.mean(latencies)), 2),
        "success_rate_pct": round(float(np.mean(success_flags)) * 100, 2),
    }

    output_payload = {"summary": summary, "details": results}
    with open("evaluation_results.json", "w", encoding="utf-8") as f:
        json.dump(output_payload, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 60)
    print("TỔNG HỢP KẾT QUẢ ĐÁNH GIÁ HỆ THỐNG (LƯU TẠI evaluation_results.json)")
    print("=" * 60)
    print(f"- Số kịch bản kiểm thử : {summary['total_questions']} câu")
    print(f"- Precision@3 trung bình: {summary['precision_at_3_pct']}% (Mục tiêu >= 85%)")
    print(f"- Faithfulness trung bình: {summary['faithfulness_pct']}% (Mục tiêu >= 95%)")
    print(f"- Latency trung bình     : {summary['avg_latency_sec']} giây (Mục tiêu <= 2.0s)")
    print(f"- Success Rate           : {summary['success_rate_pct']}%")
    print("=" * 60)


if __name__ == "__main__":
    main()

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

API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
if not API_KEY:
    raise ValueError("Không tìm thấy GEMINI_API_KEY hoặc GOOGLE_API_KEY trong tệp .env!")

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


def extract_price_constraints(query: str) -> tuple[float | None, float | None, str | None]:
    """Trích xuất khoảng giá mục tiêu (VNĐ) từ câu hỏi tự nhiên tiếng Việt."""
    q = query.lower().replace(",", ".")

    # Bỏ qua các cụm chênh lệch giá như "chênh nhau khoảng 2 triệu", "bỏ thêm hơn 2 triệu"
    q_clean = re.sub(
        r"(?:chênh(?:\s+nhau)?|bỏ thêm|thêm)\s*(?:hơn|khoảng|tầm)?\s*\d+(?:\.\d+)?\s*triệu",
        "",
        q,
    )

    # 1. Khoảng giá: "từ 15 đến 18 triệu", "khoảng 21 đến 23 triệu", "23–26 triệu"
    m_range = re.search(r"(\d+(?:\.\d+)?)\s*(?:đến|tới|-|–|~)\s*(\d+(?:\.\d+)?)\s*triệu", q_clean)
    if m_range:
        lo = float(m_range.group(1)) * 1_000_000
        hi = float(m_range.group(2)) * 1_000_000
        if hi >= 8_000_000:
            return max(0.0, lo - 1_000_000), hi + 1_000_000, "range"

    # 2. Giá trần: "dưới 30 triệu", "tối đa 28 triệu", "25 triệu quay đầu"
    m_under = re.search(r"(?:dưới|tối đa|không quá|<=)\s*(\d+(?:\.\d+)?)\s*triệu", q_clean)
    if m_under:
        hi = float(m_under.group(1)) * 1_000_000
        if hi >= 8_000_000:
            return 0.0, hi + 200_000, "under"

    m_quay_dau = re.search(r"(\d+(?:\.\d+)?)\s*triệu\s*quay đầu", q_clean)
    if m_quay_dau:
        hi = float(m_quay_dau.group(1)) * 1_000_000
        if hi >= 8_000_000:
            return 0.0, hi + 200_000, "under"

    # 3. Quanh 1 mức giá: "tầm giá 22 triệu", "khoảng 34 triệu", "quanh 25 triệu"
    m_around = re.search(r"(?:tầm giá|tầm|khoảng|quanh)\s*(\d+(?:\.\d+)?)\s*triệu", q_clean)
    if m_around:
        mid = float(m_around.group(1)) * 1_000_000
        if mid >= 8_000_000:
            return max(0.0, mid - 2_500_000), mid + 2_500_000, "around"

    return None, None, None


def hybrid_retrieve_top4(
    query: str,
    q_vector: np.ndarray,
    products: list[dict],
    prod_vectors: np.ndarray,
) -> list[dict]:
    """
    Hybrid Search (Cải tiến Phần 5):
    Kết hợp độ tương đồng Vector (Cosine Similarity) + Bộ lọc ràng buộc khoảng giá
    + Điểm thưởng khớp thuộc tính cấu trúc (tên máy, dung lượng, thông số kỹ thuật).
    """
    q_lower = query.lower()
    base_sims = np.dot(prod_vectors, q_vector).astype(np.float64)
    lo, hi, price_kind = extract_price_constraints(query)

    # Tìm dung lượng bộ nhớ khách nhắc tới (64GB, 128GB, 256GB, 512GB)
    mentioned_caps = set(re.findall(r"\b(64|128|256|512)\s*gb\b", q_lower))

    # Các từ khóa kỹ thuật quan trọng cần đối chiếu chính xác
    spec_keywords = [
        "120hz", "zoom quang 5x", "zoom 5x", "4k 120fps", "prores", "lidar",
        "usb-c", "touch id", "titan", "magsafe 25w", "camera control",
        "6.9 inch", "6.7 inch", "6.3 inch", "6.1 inch", "4.7 inch",
        "a18 pro", "a18", "a17 pro", "a16", "ray tracing", "góc siêu rộng 48mp",
    ]
    active_specs = [kw for kw in spec_keywords if kw in q_lower]

    scores = np.copy(base_sims)
    for i, p in enumerate(products):
        name_lower = p["ten_san_pham"].lower()
        name_clean = name_lower.replace(" (2022)", "")
        full_blob = (
            f"{name_lower} {p['man_hinh']} {p['chip']} {p['camera']} "
            f"{p['pin']} {p['mo_ta']} {p['phan_khuc']}"
        ).lower()

        # 1. Ràng buộc khoảng giá (ưu tiên máy đúng ngân sách, phạt máy vượt khung giá)
        if price_kind is not None:
            price = p["gia_ban_vnd"]
            if lo <= price <= hi:
                scores[i] += 0.25
            else:
                scores[i] -= 0.45

        # 2. Khớp chính xác tên máy hoặc dòng máy được hỏi trực tiếp
        if name_clean in q_lower or name_lower in q_lower:
            scores[i] += 0.55
        else:
            model_stem = re.sub(r"\s+\d+gb$", "", name_clean).strip()
            short_stem = model_stem.replace("iphone ", "").strip()
            if model_stem in q_lower or (
                len(short_stem) >= 4 and re.search(rf"\b{re.escape(short_stem)}\b", q_lower)
            ):
                scores[i] += 0.22

        # 3. Khớp dung lượng bộ nhớ
        if mentioned_caps:
            prod_cap_match = re.search(r"\b(64|128|256|512)gb\b", name_lower)
            if prod_cap_match and prod_cap_match.group(1) in mentioned_caps:
                scores[i] += 0.14
            else:
                scores[i] -= 0.08

        # 4. Khớp thông số kỹ thuật đặc trưng
        for kw in active_specs:
            if kw == "zoom 5x":
                if "zoom quang 5x" in full_blob or "tele 5x" in full_blob:
                    scores[i] += 0.12
            elif kw == "a18":
                if "a18 pro" not in q_lower and "apple a18 (" in full_blob:
                    scores[i] += 0.10
                elif "a18" in full_blob:
                    scores[i] += 0.05
            elif kw in full_blob:
                scores[i] += 0.10

        # 5. Câu hỏi hỏi mẫu "rẻ nhất" / "mềm nhất"
        if "rẻ nhất" in q_lower or "mềm nhất" in q_lower:
            scores[i] += max(0.0, (40_000_000 - p["gia_ban_vnd"]) / 250_000_000)

    top4_idx = np.argsort(scores)[::-1][:4]
    return [products[i] for i in top4_idx]


def check_faithfulness(answer: str, top4_products: list[dict]) -> tuple[bool, str]:
    """
    Kiểm tra tính trung thực (Faithfulness):
    1. Mọi mức giá VNĐ (dạng xx.xxx.000) xuất hiện trong câu trả lời phải khớp 100% giá của Top-4 sản phẩm.
    2. Câu trả lời phải nhắc tới ít nhất 1 tên mẫu máy trong Top-4 sản phẩm.
    """
    allowed_prices = {format_price_dots(p["gia_ban_vnd"]) for p in top4_products}
    allowed_prices_comma = {f"{p['gia_ban_vnd']:,}" for p in top4_products}
    all_valid_prices = allowed_prices | allowed_prices_comma

    cited_prices = re.findall(r"\b\d{1,2}[.,]\d{3}[.,]000\b", answer)
    for cp in cited_prices:
        if cp not in all_valid_prices:
            return False, f"Sai lệch giá: {cp} không nằm trong Top-4 ({sorted(allowed_prices)})"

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
    """Sinh câu trả lời tư vấn với System Prompt tối ưu chống ảo giác giá."""
    context_lines = []
    for idx, p in enumerate(top4_products, 1):
        price_str = format_price_dots(p["gia_ban_vnd"])
        accessories = ", ".join(p.get("phu_kien_goi_y", []))
        colors = ", ".join(p.get("mau_sac", []))
        context_lines.append(
            f"{idx}. {p['ten_san_pham']} | Giá: {price_str} VNĐ | "
            f"Màu sắc: {colors} | Màn hình: {p['man_hinh']} | Chip: {p['chip']} | "
            f"Camera: {p['camera']} | Pin: {p['pin']} | "
            f"Phụ kiện gợi ý mua kèm: {accessories}"
        )
    context_block = "\n".join(context_lines)

    system_instruction = (
        "Bạn là trợ lý AI tư vấn bán điện thoại Apple chính hãng tại Việt Nam. "
        "QUY TẮC BẮT BUỘC:\n"
        "1. Chỉ sử dụng thông tin sản phẩm, màu sắc và giá bán VNĐ có trong phần DỮ LIỆU KHO HÀNG.\n"
        "2. Tuyệt đối KHÔNG tự bịa thêm mẫu máy hoặc mức giá khác.\n"
        "3. Khi ghi mức giá dạng đầy đủ (ví dụ 29.490.000 VNĐ), CHỈ ghi đúng con số giá bán của sản phẩm trong kho. "
        "Nếu nhắc lại ngân sách khách hỏi hoặc mức chênh lệch giữa 2 máy, hãy viết gọn bằng chữ (ví dụ 'dưới 25 triệu', 'chênh khoảng 2,5 triệu'), không viết dạng số đầy đủ có nhiều số 0.\n"
        "4. Trả lời ngắn gọn, tự nhiên bằng tiếng Việt, nêu rõ tên đầy đủ của máy, giá bán VNĐ, điểm mạnh phù hợp nhu cầu "
        "và gợi ý thêm 1–2 phụ kiện tương thích mua kèm tùy chọn."
    )

    prompt = f"DỮ LIỆU KHO HÀNG (TOP-4 PHÙ HỢP NHẤT):\n{context_block}\n\nCÂU HỎI KHÁCH HÀNG: {question}"

    response = client.models.generate_content(
        model=GEN_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.1,
        ),
    )
    return response.text.strip()


def main():
    parser = argparse.ArgumentParser(description="Đánh giá bản cải tiến Hybrid Search (v2) trên 60 câu QA")
    parser.add_argument("--limit", type=int, default=60, help="Số lượng câu hỏi chạy thử (mặc định: 60)")
    parser.add_argument("--delay", type=float, default=2.5, help="Thời gian nghỉ giữa các lần gọi API (giây)")
    args = parser.parse_args()

    with open("produtos.json", "r", encoding="utf-8") as f:
        products = json.load(f)

    with open("qa_dataset.json", "r", encoding="utf-8") as f:
        qa_items = json.load(f)[: args.limit]

    print(f"[Hybrid Search v2] Đang nhúng vector cho {len(products)} sản phẩm...")
    prod_vectors = get_embeddings_batch([build_product_text(p) for p in products])

    print(f"[Hybrid Search v2] Đang nhúng vector cho {len(qa_items)} câu hỏi QA...")
    q_vectors = get_embeddings_batch([item["cau_hoi"] for item in qa_items])

    results = []
    precision_scores = []
    faithfulness_flags = []
    latencies = []
    success_flags = []

    print("\nBắt đầu chạy đánh giá bản cải tiến Hybrid Search (v2)...\n")
    for idx, item in enumerate(qa_items):
        t0 = time.perf_counter()

        # 1. Truy xuất Top-4 bằng Hybrid Search (Lọc giá + Vector + Thuộc tính)
        top4_products = hybrid_retrieve_top4(item["cau_hoi"], q_vectors[idx], products, prod_vectors)
        top3_ids = [p["id"] for p in top4_products[:3]]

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
        "version": "v2_hybrid_search",
        "total_questions": len(qa_items),
        "precision_at_3_pct": round(float(np.mean(precision_scores)) * 100, 2),
        "faithfulness_pct": round(float(np.mean(faithfulness_flags)) * 100, 2),
        "avg_latency_sec": round(float(np.mean(latencies)), 2),
        "success_rate_pct": round(float(np.mean(success_flags)) * 100, 2),
    }

    with open("evaluation_results_v2.json", "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "details": results}, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 66)
    print("KẾT QUẢ ĐÁNH GIÁ BẢN CẢI TIẾN HYBRID SEARCH (evaluation_results_v2.json)")
    print("=" * 66)
    print(f"- Số kịch bản kiểm thử   : {summary['total_questions']} câu")
    print(f"- Precision@3 trung bình : {summary['precision_at_3_pct']}% (Mục tiêu >= 85%)")
    print(f"- Faithfulness trung bình: {summary['faithfulness_pct']}% (Mục tiêu >= 95%)")
    print(f"- Latency trung bình     : {summary['avg_latency_sec']} giây (Mục tiêu <= 2.0s)")
    print(f"- Success Rate           : {summary['success_rate_pct']}%")

    # Tự động đối chiếu với bản gốc nếu có file evaluation_results.json
    if os.path.exists("evaluation_results.json"):
        with open("evaluation_results.json", "r", encoding="utf-8") as f:
            base = json.load(f).get("summary", {})
        if base.get("total_questions") == summary["total_questions"]:
            print("-" * 66)
            print("SO SÁNH TRƯỚC vs SAU CẢI TIẾN (BASELINE -> HYBRID SEARCH V2)")
            print(f"  Precision@3 : {base['precision_at_3_pct']}%  --->  {summary['precision_at_3_pct']}%  ({summary['precision_at_3_pct'] - base['precision_at_3_pct']:+.2f}%)")
            print(f"  Faithfulness: {base['faithfulness_pct']}%  --->  {summary['faithfulness_pct']}%  ({summary['faithfulness_pct'] - base['faithfulness_pct']:+.2f}%)")
            print(f"  Latency     : {base['avg_latency_sec']}s  --->  {summary['avg_latency_sec']}s")
    print("=" * 66)


if __name__ == "__main__":
    main()

import json
import os
import re
import time
import numpy as np
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

# ==============================================================================
# 1. CẤU HÌNH TRANG & GIAO DIỆN CSS
# ==============================================================================
st.set_page_config(
    page_title="Trợ Lý AI Tư Vấn iPhone",
    page_icon="🍎",
    layout="centered",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    div[data-testid="stChatMessage"]:has(.user-marker) {
        flex-direction: row-reverse;
        text-align: right;
        background-color: #e8f0fe;
        border-radius: 16px;
        margin-left: auto;
        width: fit-content;
        max-width: 78%;
        padding: 10px 14px;
    }
    .latency-badge {
        font-size: 0.82rem;
        color: #6b7280;
        margin-top: 4px;
    }
    .stButton > button {
        border-radius: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

EMBED_MODEL = "gemini-embedding-001"
GEN_MODEL = "gemini-3.5-flash-lite"


# ==============================================================================
# 2. KHỞI TẠO CLIENT & NẠP KHO DỮ LIỆU + VECTOR (CACHED)
# ==============================================================================
def get_api_key() -> str | None:
    """Ưu tiên lấy API Key từ biến môi trường (.env), dự phòng từ st.secrets (Streamlit Cloud)."""
    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not key:
        try:
            key = st.secrets.get("GEMINI_API_KEY") or st.secrets.get("GOOGLE_API_KEY")
        except Exception:
            key = None
    return key


@st.cache_resource
def get_genai_client(api_key: str) -> genai.Client:
    return genai.Client(api_key=api_key)


def format_price_dots(price: int) -> str:
    return f"{price:,}".replace(",", ".")


def build_product_text(p: dict) -> str:
    """Chuyển thông tin sản phẩm JSON thành văn bản giàu ngữ nghĩa để nhúng Vector."""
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


@st.cache_resource(show_spinner="Đang nạp kho dữ liệu 30 mẫu iPhone và khởi tạo Vector...")
def load_catalog_and_vectors(_client: genai.Client, json_path: str = "produtos.json"):
    with open(json_path, "r", encoding="utf-8") as f:
        products = json.load(f)

    texts = [build_product_text(p) for p in products]
    response = _client.models.embed_content(model=EMBED_MODEL, contents=texts)
    vectors = np.array([e.values for e in response.embeddings], dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    vectors = vectors / norms
    return products, vectors


# ==============================================================================
# 3. CƠ CHẾ TRUY XUẤT HYBRID SEARCH V2 (LỌC GIÁ + VECTOR + THUỘC TÍNH)
# ==============================================================================
def extract_price_constraints(query: str) -> tuple[float | None, float | None, str | None]:
    """Trích xuất khoảng giá mục tiêu (VNĐ) từ câu hỏi tự nhiên tiếng Việt."""
    q = query.lower().replace(",", ".")
    q_clean = re.sub(
        r"(?:chênh(?:\s+nhau)?|bỏ thêm|thêm)\s*(?:hơn|khoảng|tầm)?\s*\d+(?:\.\d+)?\s*triệu",
        "",
        q,
    )

    m_range = re.search(r"(\d+(?:\.\d+)?)\s*(?:đến|tới|-|–|~)\s*(\d+(?:\.\d+)?)\s*triệu", q_clean)
    if m_range:
        lo = float(m_range.group(1)) * 1_000_000
        hi = float(m_range.group(2)) * 1_000_000
        if hi >= 8_000_000:
            return max(0.0, lo - 1_000_000), hi + 1_000_000, "range"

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

    m_around = re.search(r"(?:tầm giá|tầm|khoảng|quanh)\s*(\d+(?:\.\d+)?)\s*triệu", q_clean)
    if m_around:
        mid = float(m_around.group(1)) * 1_000_000
        if mid >= 8_000_000:
            return max(0.0, mid - 2_500_000), mid + 2_500_000, "around"

    return None, None, None


def hybrid_retrieve_top4(
    client: genai.Client,
    query: str,
    products: list[dict],
    prod_vectors: np.ndarray,
    sidebar_price_range: tuple[int, int],
    sidebar_need: str,
) -> list[dict]:
    """Lọc theo Sidebar (nếu người dùng thu hẹp) + Hybrid Search (Lọc giá + Vector + Thuộc tính)."""
    # Lọc sơ bộ theo thanh Sidebar
    min_vnd, max_vnd = sidebar_price_range[0] * 1_000_000, sidebar_price_range[1] * 1_000_000
    filtered_indices = []
    for idx, p in enumerate(products):
        price_ok = min_vnd <= p["gia_ban_vnd"] <= max_vnd
        need_ok = (sidebar_need == "Tất cả nhu cầu") or (sidebar_need in p.get("nhom_nhu_cau", []))
        if price_ok and need_ok:
            filtered_indices.append(idx)

    # Nếu bộ lọc Sidebar quá hẹp (không có máy nào), tự động mở rộng lại toàn bộ kho
    if not filtered_indices:
        filtered_indices = list(range(len(products)))

    sub_products = [products[i] for i in filtered_indices]
    sub_vectors = prod_vectors[filtered_indices]

    # Nhúng câu hỏi thành Vector
    q_resp = client.models.embed_content(model=EMBED_MODEL, contents=[query])
    q_vec = np.array(q_resp.embeddings[0].values, dtype=np.float32)
    q_norm = np.linalg.norm(q_vec)
    if q_norm > 0:
        q_vec = q_vec / q_norm

    q_lower = query.lower()
    base_sims = np.dot(sub_vectors, q_vec).astype(np.float64)
    lo, hi, price_kind = extract_price_constraints(query)

    mentioned_caps = set(re.findall(r"\b(64|128|256|512)\s*gb\b", q_lower))
    spec_keywords = [
        "120hz", "zoom quang 5x", "zoom 5x", "4k 120fps", "prores", "lidar",
        "usb-c", "touch id", "titan", "magsafe 25w", "camera control",
        "6.9 inch", "6.7 inch", "6.3 inch", "6.1 inch", "4.7 inch",
        "a18 pro", "a18", "a17 pro", "a16", "ray tracing", "góc siêu rộng 48mp",
    ]
    active_specs = [kw for kw in spec_keywords if kw in q_lower]

    scores = np.copy(base_sims)
    for i, p in enumerate(sub_products):
        name_lower = p["ten_san_pham"].lower()
        name_clean = name_lower.replace(" (2022)", "")
        full_blob = (
            f"{name_lower} {p['man_hinh']} {p['chip']} {p['camera']} "
            f"{p['pin']} {p['mo_ta']} {p['phan_khuc']}"
        ).lower()

        if price_kind is not None:
            price = p["gia_ban_vnd"]
            if lo <= price <= hi:
                scores[i] += 0.25
            else:
                scores[i] -= 0.45

        if name_clean in q_lower or name_lower in q_lower:
            scores[i] += 0.55
        else:
            model_stem = re.sub(r"\s+\d+gb$", "", name_clean).strip()
            short_stem = model_stem.replace("iphone ", "").strip()
            if model_stem in q_lower or (
                len(short_stem) >= 4 and re.search(rf"\b{re.escape(short_stem)}\b", q_lower)
            ):
                scores[i] += 0.22

        if mentioned_caps:
            prod_cap_match = re.search(r"\b(64|128|256|512)gb\b", name_lower)
            if prod_cap_match and prod_cap_match.group(1) in mentioned_caps:
                scores[i] += 0.14
            else:
                scores[i] -= 0.08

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

        if "rẻ nhất" in q_lower or "mềm nhất" in q_lower:
            scores[i] += max(0.0, (40_000_000 - p["gia_ban_vnd"]) / 250_000_000)

    top_k = min(4, len(sub_products))
    top_idx = np.argsort(scores)[::-1][:top_k]
    return [sub_products[i] for i in top_idx]


def generate_answer(
    client: genai.Client,
    user_query: str,
    top4_products: list[dict],
    chat_history: list[dict],
) -> str:
    """Sinh câu trả lời tư vấn chuẩn xác kèm gợi ý bán chéo phụ kiện tương thích."""
    context_lines = []
    for idx, p in enumerate(top4_products, 1):
        price_str = format_price_dots(p["gia_ban_vnd"])
        colors = ", ".join(p.get("mau_sac", []))
        accessories = ", ".join(p.get("phu_kien_goi_y", []))
        context_lines.append(
            f"{idx}. {p['ten_san_pham']} | Giá: {price_str} VNĐ | Tồn kho: {p.get('ton_kho', 0)} máy | "
            f"Màu sắc: {colors} | Màn hình: {p['man_hinh']} | Chip: {p['chip']} | "
            f"Camera: {p['camera']} | Pin: {p['pin']} | "
            f"Mô tả: {p['mo_ta']} | Phụ kiện gợi ý mua kèm (tùy chọn): {accessories}"
        )
    context_block = "\n".join(context_lines)

    # Giữ 4 tin nhắn gần nhất để duy trì mạch hội thoại tự nhiên
    recent_turns = chat_history[-4:]
    history_text = ""
    if recent_turns:
        lines = []
        for m in recent_turns:
            role_label = "Khách hàng" if m["role"] == "user" else "Trợ lý"
            lines.append(f"{role_label}: {m['content']}")
        history_text = "LỊCH SỬ HỘI THOẠI GẦN ĐÂY:\n" + "\n".join(lines) + "\n\n"

    system_instruction = (
        "Bạn là trợ lý AI tư vấn bán điện thoại Apple chính hãng (iPhone) tại Việt Nam, "
        "thân thiện, súc tích và chuyên nghiệp.\n"
        "QUY TẮC BẮT BUỘC:\n"
        "1. Chỉ sử dụng thông tin sản phẩm, màu sắc, tồn kho và giá bán VNĐ có trong phần DỮ LIỆU KHO HÀNG.\n"
        "2. Tuyệt đối KHÔNG bịa thêm mẫu máy, thông số hoặc giá bán ngoài dữ liệu được cung cấp.\n"
        "3. Nếu khách hỏi về quà tặng kèm hoặc khuyến mãi, hãy trả lời trung thực rằng cửa hàng đang áp dụng "
        "mức giá trợ giá tốt nhất trực tiếp vào sản phẩm (không tặng kèm miễn phí), đồng thời gợi ý các phụ kiện "
        "mua kèm tùy chọn tương thích với đời máy.\n"
        "4. Trình bày rõ ràng tên đầy đủ của máy, giá bán VNĐ, điểm mạnh sát nhu cầu khách hàng.\n"
        "5. Cuối câu trả lời, luôn thêm mục ngắn **🎧 Gợi ý phụ kiện tương thích (tùy chọn mua kèm):** "
        "liệt kê 2–3 phụ kiện từ trường 'Phụ kiện gợi ý mua kèm' của mẫu máy nổi bật nhất."
    )

    prompt = (
        f"{history_text}"
        f"DỮ LIỆU KHO HÀNG (TOP-4 PHÙ HỢP NHẤT):\n{context_block}\n\n"
        f"CÂU HỎI HIỆN TẠI CỦA KHÁCH HÀNG: {user_query}"
    )

    response = client.models.generate_content(
        model=GEN_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.15,
        ),
    )
    return response.text.strip()


# ==============================================================================
# 4. GIAO DIỆN CHÍNH & SIDEBAR STREAMLIT
# ==============================================================================
api_key = get_api_key()
if not api_key:
    st.error("Không tìm thấy `GEMINI_API_KEY`. Vui lòng kiểm tra lại tệp `.env` hoặc Secrets trên Streamlit Cloud.")
    st.stop()

client = get_genai_client(api_key)
products, prod_vectors = load_catalog_and_vectors(client)

# --- SIDEBAR ---
with st.sidebar:
    st.title("🍎 Bộ Lọc Tư Vấn")
    st.caption("Nhóm 11 – Lớp 75DCTT23 | RAG + Gemini")

    price_range = st.slider(
        "💰 Khoảng ngân sách (triệu VNĐ)",
        min_value=9,
        max_value=40,
        value=(9, 40),
        step=1,
    )

    need_options = [
        "Tất cả nhu cầu",
        "Chụp ảnh & Quay phim chuyên nghiệp",
        "Chơi game hiệu năng cao",
        "Thời lượng pin bền bỉ",
        "Phân khúc giá tiết kiệm / Phổ thông",
    ]
    selected_need = st.selectbox("🎯 Nhóm nhu cầu chính", need_options)

    # Đếm số mẫu thỏa mãn bộ lọc Sidebar
    matched_count = sum(
        1
        for p in products
        if (price_range[0] * 1_000_000 <= p["gia_ban_vnd"] <= price_range[1] * 1_000_000)
        and (selected_need == "Tất cả nhu cầu" or selected_need in p.get("nhom_nhu_cau", []))
    )
    st.info(f"📦 Kho hàng hiện khớp **{matched_count}/30** phiên bản iPhone.")

    show_rag_debug = st.checkbox("🔍 Hiển thị Top-4 máy RAG truy xuất", value=True)

    st.divider()
    st.markdown(
        "**⚙️ Kiến trúc hệ thống**\n"
        "- Kho tri thức: `30` phiên bản iPhone\n"
        "- Truy xuất: Hybrid Search + `gemini-embedding-001`\n"
        "- Sinh phản hồi: `Gemini 3.5 Flash-Lite`\n"
        "- Độ đo QA (60 câu): **P@3 = 94.17%**"
    )

    if st.button("🗑️ Xóa lịch sử trò chuyện", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# --- HEADER CHÍNH ---
st.title("🍎 Trợ Lý AI Tư Vấn iPhone")
st.caption("Tích hợp Google Gemini API & Kiến trúc Hybrid RAG • Tư vấn giá VNĐ & phụ kiện tương thích")

if "messages" not in st.session_state:
    st.session_state.messages = []

# Nút câu hỏi gợi ý mẫu khi chưa có hội thoại
if not st.session_state.messages:
    st.markdown("💡 **Chọn nhanh câu hỏi gợi ý hoặc nhập nhu cầu của bạn bên dưới:**")
    sample_questions = [
        "📸 Quay vlog cần zoom 5x dưới 30 triệu chọn máy nào?",
        "🎮 Chơi game mượt màn 120Hz tầm giá 21–24 triệu?",
        "🔋 Pin trâu màn 6.7 inch dưới 18 triệu cho chạy xe?",
        "🎓 Sinh viên ngân sách dưới 12 triệu nên mua máy nào?",
    ]
    cols = st.columns(2)
    for idx, q_text in enumerate(sample_questions):
        if cols[idx % 2].button(q_text, key=f"sample_{idx}", use_container_width=True):
            # Bỏ emoji đầu câu cho gọn khi gửi vào chatbot
            st.session_state.pending_prompt = q_text.split(" ", 1)[1]
            st.rerun()

# Hiển thị lịch sử chat
for msg in st.session_state.messages:
    avatar = "🧑‍💻" if msg["role"] == "user" else "🍎"
    with st.chat_message(msg["role"], avatar=avatar):
        if msg["role"] == "user":
            st.markdown('<span class="user-marker"></span>' + msg["content"], unsafe_allow_html=True)
        else:
            st.markdown(msg["content"])
            if "latency" in msg:
                st.markdown(
                    f'<div class="latency-badge">⏱️ Độ trễ phản hồi (Latency): {msg["latency"]:.2f} giây</div>',
                    unsafe_allow_html=True,
                )
            if show_rag_debug and msg.get("retrieved"):
                with st.expander("🔍 Xem Top-4 mẫu máy Hybrid RAG vừa truy xuất"):
                    for rank, item in enumerate(msg["retrieved"], 1):
                        st.markdown(
                            f"**{rank}. {item['ten_san_pham']}** — `{format_price_dots(item['gia_ban_vnd'])} VNĐ` "
                            f"| {item['chip']} | {item['pin']}"
                        )

# Xử lý câu hỏi mới (từ ô nhập chat hoặc từ nút gợi ý mẫu)
user_input = st.chat_input("Nhập nhu cầu của bạn (ví dụ: iPhone chụp ảnh đẹp dưới 25 triệu)...")
if "pending_prompt" in st.session_state:
    user_input = st.session_state.pop("pending_prompt")

if user_input:
    # Hiển thị tin nhắn khách hàng
    with st.chat_message("user", avatar="🧑‍💻"):
        st.markdown('<span class="user-marker"></span>' + user_input, unsafe_allow_html=True)

    history_before = list(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": user_input})

    # Truy xuất & sinh phản hồi
    with st.chat_message("assistant", avatar="🍎"):
        with st.spinner("Đang tìm kiếm mẫu iPhone phù hợp nhất..."):
            t0 = time.perf_counter()
            try:
                top4 = hybrid_retrieve_top4(
                    client=client,
                    query=user_input,
                    products=products,
                    prod_vectors=prod_vectors,
                    sidebar_price_range=price_range,
                    sidebar_need=selected_need,
                )
                reply = generate_answer(client, user_input, top4, history_before)
                elapsed = time.perf_counter() - t0
            except Exception as exc:
                top4 = []
                reply = f"Xin lỗi, hệ thống gặp sự cố kết nối API: `{exc}`. Bạn vui lòng thử lại sau vài giây nhé!"
                elapsed = time.perf_counter() - t0

        st.markdown(reply)
        st.markdown(
            f'<div class="latency-badge">⏱️ Độ trễ phản hồi (Latency): {elapsed:.2f} giây</div>',
            unsafe_allow_html=True,
        )
        if show_rag_debug and top4:
            with st.expander("🔍 Xem Top-4 mẫu máy Hybrid RAG vừa truy xuất"):
                for rank, item in enumerate(top4, 1):
                    st.markdown(
                        f"**{rank}. {item['ten_san_pham']}** — `{format_price_dots(item['gia_ban_vnd'])} VNĐ` "
                        f"| {item['chip']} | {item['pin']}"
                    )

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": reply,
            "latency": elapsed,
            "retrieved": top4,
        }
    )

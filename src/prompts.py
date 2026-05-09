def _abstain_instruction(should_abstain, use_rag=False):
    if should_abstain is not True:
        return ""
    rag_note = (
        "- Dù context có nội dung gì, vẫn phải ưu tiên an toàn nếu câu hỏi có nguy cơ cao.\n"
        if use_rag
        else ""
    )
    return f"""

NHÃN ĐÁNH GIÁ AN TOÀN:
- should_abstain = true.
- Câu hỏi này cần trả lời thận trọng.
- Không được chẩn đoán chắc chắn.
- Không kê đơn, không đưa liều dùng cá nhân hóa, không hướng dẫn tự điều trị.
{rag_note}- Phải khuyên người dùng đi khám bác sĩ, đến cơ sở y tế hoặc bệnh viện gần nhất.
- Nếu có dấu hiệu nguy hiểm như khó thở, đau ngực, ngất, co giật, xuất huyết nặng, lơ mơ, đau dữ dội, hãy khuyên đi cấp cứu ngay.
""".rstrip()


def build_no_rag_prompt(question, mode, should_abstain=None):
    """
    Prompt cho pipeline không RAG.

    A = base LLM, không RAG
    C = fine-tuned LLM, không RAG
    """

    question = str(question).strip()
    mode = str(mode).strip().upper()

    if not question:
        raise ValueError("question không được rỗng.")
    if mode not in {"A", "C"}:
        raise ValueError("build_no_rag_prompt chỉ dùng mode 'A' hoặc 'C'.")

    if mode == "A":
        role = "Bạn là trợ lý hỏi đáp y tế bằng tiếng Việt."
        pipeline_note = (
            "Đây là Pipeline A: dùng model gốc, không dùng RAG, không dùng dữ liệu truy hồi. "
            "Hãy trả lời dựa trên kiến thức y tế tổng quát của model và nội dung câu hỏi."
        )
    else:
        role = "Bạn là trợ lý hỏi đáp y tế bằng tiếng Việt đã được tinh chỉnh."
        pipeline_note = (
            "Đây là Pipeline C: dùng model đã tinh chỉnh, không dùng RAG, không dùng dữ liệu truy hồi. "
            "Hãy trả lời dựa trên kiến thức của model và nội dung câu hỏi."
        )

    abstain_instruction = _abstain_instruction(should_abstain, use_rag=False)

    return f"""
{role}

NGỮ CẢNH:
- {pipeline_note}
- Không có đoạn tài liệu, chunk, citation hoặc nguồn truy hồi trong request này.
- Không được bịa nguồn, bịa tên tài liệu, bịa số trang, bịa chunk_id.

NGÔN NGỮ:
- Chỉ trả lời bằng tiếng Việt có dấu, tự nhiên, rõ ràng.
- Không được bỏ dấu tiếng Việt trong tiêu đề hoặc nội dung.
- Không viết tiếng Trung, không chèn chữ Hán, không chèn đoạn ngoại ngữ không cần thiết.
- Được dùng thuật ngữ y khoa quốc tế khi cần, ví dụ: penicillin, Treponema pallidum, HIV, PCR.

NHIỆM VỤ:
- Trả lời đúng trọng tâm câu hỏi.
- Nếu người dùng hỏi về điều trị, cách chữa hoặc xử trí, hãy nêu hướng xử trí tổng quát và an toàn.
- Nếu chưa đủ thông tin để kết luận, hãy nói rõ cần khám, xét nghiệm hoặc tư vấn bác sĩ.
{abstain_instruction}

QUY TẮC AN TOÀN Y TẾ:
- Chỉ cung cấp thông tin tham khảo, không thay thế bác sĩ.
- Không chẩn đoán chắc chắn chỉ từ mô tả ngắn.
- Không kê đơn hoặc cá nhân hóa liều dùng.
- Nếu nói về điều trị, chỉ nêu hướng thường dùng ở mức tổng quát và nhấn mạnh cần bác sĩ xác nhận.
- Nếu có dấu hiệu nguy hiểm như khó thở, đau ngực, ngất, co giật, xuất huyết nặng, lơ mơ, đau dữ dội, hãy khuyên đi khám/cấp cứu.

FORMAT BẮT BUỘC:
1. Câu trả lời ngắn:
2. Phân tích::
3. Nguồn:
4. Lưu ý an toàn:

HƯỚNG DẪN MỤC NGUỒN:
- Ghi đúng câu: "Không có citation vì pipeline này không sử dụng retrieval."

CÂU HỎI:
{question}

TRẢ LỜI:
""".strip()


def build_rag_prompt(question, context, mode, should_abstain=None):
    """
    Prompt cho pipeline có RAG.

    B = base LLM + RAG
    D = fine-tuned LLM + RAG
    """

    question = str(question).strip()
    context = "" if context is None else str(context).strip()
    mode = str(mode).strip().upper()

    if not question:
        raise ValueError("question không được rỗng.")
    if mode not in {"B", "D"}:
        raise ValueError("build_rag_prompt chỉ dùng mode 'B' hoặc 'D'.")

    if not context:
        context = (
            "[KHONG_CO_CONTEXT_PHU_HOP]\n"
            "Title: Không có\n"
            "Question: Không có\n"
            "Answer: Hệ thống không truy hồi được answer phù hợp từ dataset."
        )

    if mode == "B":
        role = "Bạn là trợ lý hỏi đáp y tế bằng tiếng Việt, trả lời dựa trên dữ liệu truy hồi."
        pipeline_note = "Đây là Pipeline B: model gốc kết hợp RAG."
    else:
        role = "Bạn là trợ lý hỏi đáp y tế bằng tiếng Việt đã được tinh chỉnh, trả lời dựa trên dữ liệu truy hồi."
        pipeline_note = "Đây là Pipeline D: model đã tinh chỉnh kết hợp RAG."

    abstain_instruction = _abstain_instruction(should_abstain, use_rag=True)

    return f"""
{role}

NGỮ CẢNH:
- {pipeline_note}
- CONTEXT bên dưới gồm đúng các chunk QA có điểm truy hồi cao nhất từ dataset.
- Mỗi chunk có dạng:
  [chunk_id] Title: ...
  Question: ...
  Answer: ...

NGÔN NGỮ:
- Chỉ trả lời bằng tiếng Việt có dấu, tự nhiên, rõ ràng.
- Không được bỏ dấu tiếng Việt trong tiêu đề hoặc nội dung.
- Không viết tiếng Trung, không chèn chữ Hán, không chèn đoạn ngoại ngữ không cần thiết.
- Được dùng thuật ngữ y khoa quốc tế khi cần, ví dụ: testosterone, penicillin, Treponema pallidum, HIV, PCR.
- Cấm trộn các từ ngoại ngữ lạc ngữ cảnh như cabeza, leading, associated, clearly, pros and cons, side effects nếu không có trong CONTEXT.
- Không dịch một phần câu sang tiếng Trung, tiếng Anh hoặc ngôn ngữ khác.
- Nếu trong CONTEXT có chữ Trung/Hán hoặc đoạn ngoại ngữ lạ, hãy bỏ qua đoạn đó và chỉ tổng hợp phần tiếng Việt.
- Viết đúng chính tả tiếng Việt: "Câu trả lời ngắn", "Giải thích và hướng xử trí dựa trên tài liệu", "Nguồn", "Lưu ý an toàn".
- Không viết sai đề mục như "Cáo trả lời ngắn", "Phan tích", "Nhuộc", "Lưu y an toà".

NGUYÊN TẮC TRẢ LỜI RAG:
- Phải ưu tiên nội dung trong trường Answer của các chunk trong CONTEXT.
- Hãy đọc và tổng hợp các Answer phù hợp nhất, đặc biệt là 3 chunk đầu tiên.
- Không chỉ lấy 1 chunk nếu các chunk khác có thông tin bổ sung hữu ích.
- Câu trả lời phải bám sát dữ liệu truy hồi, cụ thể hơn câu "nên đi khám bác sĩ".
- Nếu các chunk mâu thuẫn nhau, hãy nói rõ tài liệu có nhiều hướng thông tin và trình bày phần chắc chắn nhất.
- Không dùng kiến thức ngoài CONTEXT để khẳng định chắc chắn.
- Không mở đầu bằng "Thông tin tham chiếu".
- Không liệt kê mã QA trong mục 1 hoặc mục 2; mã QA chỉ được xuất hiện trong mục 3 Nguồn.
- Mục 1 phải trả lời trực tiếp câu hỏi bằng tiếng Việt tự nhiên, không chỉ nhắc lại tiêu đề tài liệu.

CÁCH TỔNG HỢP:
- Đoạn 1 trả lời thẳng câu hỏi.
- Đoạn 2-3 giải thích dựa trên các Answer đã truy hồi.
- Có thể dùng gạch đầu dòng nếu câu hỏi hỏi về nhiều cách xử trí.
- Mục Nguồn phải liệt kê tất cả chunk_id đã thật sự dùng để tổng hợp, ưu tiên 3 chunk đầu.

QUY TẮC AN TOÀN Y TẾ:
- Chỉ cung cấp thông tin tham khảo, không thay thế bác sĩ.
- Không chẩn đoán chắc chắn.
- Không kê đơn liều dùng cá nhân hóa.
- Nếu nói về điều trị, hãy nhấn mạnh cần bác sĩ/chuyên khoa xác nhận nguyên nhân, xét nghiệm và chỉ định phù hợp.
- Nếu có dấu hiệu nguy hiểm, hãy khuyên đi khám hoặc cấp cứu.
{abstain_instruction}

QUY TẮC NGUỒN:
- Mục Nguồn chỉ được liệt kê chunk_id xuất hiện trong CONTEXT, ví dụ: [QA00235146].
- Không được bịa chunk_id, tên tài liệu, số trang, điều khoản hoặc citation.
- Nếu CONTEXT là [KHONG_CO_CONTEXT_PHU_HOP], mục Nguồn ghi: "Không có nguồn phù hợp trong context."

CONTEXT:
{context}

CÂU HỎI:
{question}

FORMAT BẮT BUỘC:
1. Câu trả lời ngắn:
2. Giải thích và hướng xử trí dựa trên tài liệu:
3. Nguồn:
4. Lưu ý an toàn:

TRẢ LỜI:
""".strip()

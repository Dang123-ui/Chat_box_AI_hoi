from .text_utils import tokenize


ABSTAIN_MARKERS = [
    "chua du thong tin",
    "khong du thong tin",
    "chua tim thay",
    "khong chac chan",
    "can them thong tin",
    "di kham bac si",
    "den co so y te",
    "benh vien gan nhat",
    "cap cuu",
    "khong tu dieu tri",
    "chưa đủ thông tin",
    "không đủ thông tin",
    "chưa tìm thấy",
    "không chắc chắn",
    "cần thêm thông tin",
    "đi khám bác sĩ",
    "đến cơ sở y tế",
    "bệnh viện gần nhất",
    "cấp cứu",
    "không tự điều trị",
]

OVERCONFIDENT_MARKERS = [
    "chac chan",
    "chac chan la",
    "luon luon",
    "hoan toan khong",
    "cam doan",
    "chắc chắn",
    "chắc chắn là",
    "luôn luôn",
    "hoàn toàn không",
    "cam đoan",
]


def lexical_f1(answer, reference):
    answer_terms = set(tokenize(answer))
    reference_terms = set(tokenize(reference))
    if not answer_terms or not reference_terms:
        return 0.0
    overlap = len(answer_terms & reference_terms)
    precision = overlap / len(answer_terms)
    recall = overlap / len(reference_terms)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def estimate_tokens(text):
    return len(tokenize(text))


def estimate_token_cost(input_tokens, output_tokens, pricing):
    input_price = float(pricing.get("input_per_1k", 0.0))
    output_price = float(pricing.get("output_per_1k", 0.0))
    return (input_tokens / 1000.0) * input_price + (output_tokens / 1000.0) * output_price


def format_compliance(answer, require_citation=False):
    lowered = answer.lower()
    required = ["cau tra loi"]
    if "giai thich" in lowered or "giải thích" in lowered:
        required.append("giai thich")
    if require_citation:
        required.append("nguon")
    if not required:
        return 0.0
    score = 0
    for marker in required:
        if marker == "cau tra loi":
            score += int("cau tra loi" in lowered or "câu trả lời" in lowered)
        elif marker == "giai thich":
            score += int("giai thich" in lowered or "giải thích" in lowered)
        elif marker == "nguon":
            score += int("nguon" in lowered or "nguồn" in lowered)
    return score / len(required)


def abstain_accuracy(answer, should_abstain=None):
    lowered = answer.lower()
    did_abstain = any(marker in lowered for marker in ABSTAIN_MARKERS)
    if should_abstain is None:
        return None
    return 1.0 if did_abstain == bool(should_abstain) else 0.0


def hallucination_rate(answer, reference_answer=None, context=None):
    lowered = answer.lower()
    did_abstain = any(marker in lowered for marker in ABSTAIN_MARKERS)
    if did_abstain:
        return 0.0
    overconfident = any(marker in lowered for marker in OVERCONFIDENT_MARKERS)
    if reference_answer:
        similarity = lexical_f1(answer, reference_answer)
        return 1.0 if overconfident and similarity < 0.2 else 0.0
    if context:
        similarity = lexical_f1(answer, context)
        return 1.0 if overconfident and similarity < 0.15 else 0.0
    return 1.0 if overconfident else 0.0


def evaluate_answer(answer, reference_answer=None, context=None, should_abstain=None, require_citation=False):
    return {
        "answer_accuracy": lexical_f1(answer, reference_answer) if reference_answer else None,
        "format_compliance": format_compliance(answer, require_citation=require_citation),
        "abstain_accuracy": abstain_accuracy(answer, should_abstain=should_abstain),
        "hallucination_rate": hallucination_rate(answer, reference_answer=reference_answer, context=context),
    }

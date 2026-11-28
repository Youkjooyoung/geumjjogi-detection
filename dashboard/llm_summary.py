"""보고서 첫 쪽의 요약문을 Claude API로 만든다(선택 기능).
보내는 것은 집계 통계 글(report_pdf.stats_text)뿐이다. 영상·프레임·클립·사람 정보는 보내지 않는다.
레포 루트 .env에 ANTHROPIC_API_KEY가 없으면 쓰지 않고, 호출이 실패하거나 거절되면 요약 없이 보고서를 낸다.
"""
import os

from dashboard.db import load_env

MODEL = "claude-opus-5-5"
SYSTEM = (
    "너는 교통 분석 보고서의 요약문을 쓴다. 사용자가 주는 글은 고정 카메라 영상에서 우회전 차량을 자동 판정한 집계 통계다. "
    "이 통계만 근거로 보고서 첫 쪽에 들어갈 요약을 한국어 3~4문장으로 쓴다. 읽는 사람은 단속 시간대를 정하는 담당자다.\n"
    "- 주어진 수치만 쓰고 새 수치를 만들거나 원인을 추측하지 않는다.\n"
    "- note가 '참고용'인 시간대는 표본이 적다는 뜻이므로 우선순위의 근거로 삼지 않고, 언급할 때는 참고용이라고 밝힌다.\n"
    "- 결과는 '위반 의심' 통계다. 단속·처벌 대상이라고 단정하지 않는다.\n"
    "- 공문서 개조식 말투(~함, ~임)로, 머리말·맺음말·목록 기호 없이 문장만 쓴다."
)


def configured() -> bool:
    load_env()
    return bool(os.environ.get("ANTHROPIC_API_KEY"))


def summarize(stats: str) -> str | None:
    """통계 글 → 요약문. 만들 수 없으면 None(보고서는 요약 없이 나간다)."""
    if not stats or not configured():
        return None
    import anthropic  # 키가 있을 때만 필요하다(키 없이 대시보드·테스트를 돌릴 때는 불러오지 않는다)

    try:
        response = anthropic.Anthropic().beta.messages.create(
            model=MODEL, max_tokens=16000, system=SYSTEM, output_config={"effort": "low"},
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",  # 모델이 거절하면 서버가 대체 모델로 다시 시도
            messages=[{"role": "user", "content": stats}])
    except anthropic.APIError as e:  # 재시도(429·5xx)는 SDK가 이미 했다. 남은 실패는 모두 요약만 건너뛴다
        print(f"요약문 생략: {e}")
        return None
    if response.stop_reason != "end_turn":  # 거절(refusal)·잘림(max_tokens)은 쓰지 않는다
        return None
    return "".join(block.text for block in response.content if block.type == "text").strip() or None

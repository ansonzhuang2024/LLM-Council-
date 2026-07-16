"""R5.3: Run judgment-type questions through both prompt profiles for manual comparison.

Usage:
    uv run python -m scripts.compare_profiles [questions.txt]

questions.txt: one question per line (defaults to the 5 built-in samples).
Output: scripts/profile_comparison.md — per question, the Chairman's final
answer under "default" vs "critique", side by side for human judgment
(count of counterexamples and surfaced hidden premises).
"""

import asyncio
import sys
from pathlib import Path

from backend.council import run_full_council

DEFAULT_QUESTIONS = [
    "审视我的方案：我们计划把所有 MLCC 供应集中到单一供应商以换取 8% 的年降，锁三年长约。",
    "审视我的观点：AI 编程助手将在 5 年内让初级程序员岗位消失，企业应停止校招初级开发。",
    "审视我的计划：用 LLM 完全替代人工做供应商风险评级，直接接入采购决策流程。",
    "审视我的判断：NAND 价格已见底，现在应该把全年需求一次性锁价买入。",
    "审视我的方案：团队全面转向远程办公并砍掉一半办公室面积来降本。",
]

OUTPUT_PATH = Path(__file__).parent / "profile_comparison.md"


async def run_one(question: str, profile: str) -> str:
    _, _, stage3, _ = await run_full_council(question, profile=profile)
    return stage3.get("response", "(no response)")


async def main() -> None:
    if len(sys.argv) > 1:
        questions = [
            line.strip()
            for line in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        questions = DEFAULT_QUESTIONS

    sections = ["# Profile Comparison: default vs critique\n"]
    for index, question in enumerate(questions, start=1):
        print(f"[{index}/{len(questions)}] {question[:40]}…")
        default_answer = await run_one(question, "default")
        critique_answer = await run_one(question, "critique")
        sections.append(
            f"## Q{index}: {question}\n\n"
            f"### default\n\n{default_answer}\n\n"
            f"### critique\n\n{critique_answer}\n"
        )

    OUTPUT_PATH.write_text("\n\n".join(sections), encoding="utf-8")
    print(f"Written to {OUTPUT_PATH}")


if __name__ == "__main__":
    asyncio.run(main())

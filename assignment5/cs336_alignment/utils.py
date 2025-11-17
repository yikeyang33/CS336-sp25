from typing import Any
import re

def parse_mmlu_response(
    mmlu_example: dict[str, Any],
    model_output: str, 
) -> str | None:
    if not model_output or not isinstance(model_output, str):
        return None
    
    text = model_output.strip().upper()

    # 1️⃣ 直接匹配 A/B/C/D
    match = re.search(r"\b([ABCD])\b", text)
    if match:
        return match.group(1)
    else: return None

def parse_gsm8k_response(
    model_output: str,
)-> str | None:
    numbers = re.findall(r"-?\d+(?:\.\d+)?", model_output)

    if numbers:
        return numbers[-1]
    else:
        return None
"""Sampling form migration and validation, mapped to trainer-native knobs."""
import json
import math

DEFAULT_PROMPT = "a lighthouse on a rocky coast at sunset"
DEFAULT_ROWS = json.dumps([{"prompt": DEFAULT_PROMPT, "seed": "0"}], ensure_ascii=False)


def prompt_rows(values):
    raw = values.get("sample_prompts")
    if raw is None or raw == "":
        return [{"prompt": values.get("sample_prompt", DEFAULT_PROMPT), "seed": "0"}]
    try:
        rows = json.loads(raw) if isinstance(raw, str) else raw
        if not isinstance(rows, list) or any(not isinstance(r, dict) for r in rows):
            raise ValueError
        return [{"prompt": str(r.get("prompt", "")), "seed": str(r.get("seed", "0"))} for r in rows]
    except (ValueError, TypeError):
        raise ValueError("采样提示词列表格式错误，请在采样设置中重新填写。") from None


def sample_config(values):
    def number(key, minimum, maximum=None):
        try:
            value = int(values[key])
            if value < minimum or (maximum is not None and value > maximum):
                raise ValueError
            return value
        except (TypeError, ValueError, KeyError):
            raise ValueError(f"{key} 必须是 {minimum}" + (f"～{maximum}" if maximum is not None else " 以上") + "的整数。") from None
    every = number("sample_every", 0)
    if not every:
        return {"SAMPLE_EVERY": 0}
    rows = prompt_rows(values)
    if not rows or any(not r["prompt"].strip() for r in rows):
        raise ValueError("开启采样后，每条提示词都需填写内容；不用的条目请删除。")
    seeds = []
    for i, row in enumerate(rows):
        try:
            seed = int(row["seed"])
            if not 0 <= seed <= 2**63 - 1:
                raise ValueError
            seeds.append(seed)
        except (ValueError, TypeError):
            raise ValueError(f"第 {i + 1} 条采样种子必须为 0～{2**63 - 1} 的整数。") from None
    width, height = number("sample_width", 16), number("sample_height", 16)
    if width % 16 or height % 16:
        raise ValueError("采样宽高必须为 16 的倍数，例如 512、768、1024。")
    try:
        cfg = float(values["sample_cfg"])
        if not math.isfinite(cfg) or cfg < 0:
            raise ValueError
    except (ValueError, TypeError):
        raise ValueError("采样 CFG 必须为有限的非负数。") from None
    return {"SAMPLE_EVERY": every, "SAMPLE_PROMPTS": [r["prompt"].strip() for r in rows],
            "SAMPLE_SEEDS": seeds, "SAMPLE_SIZE": (height, width),
            "SAMPLE_STEPS": number("sample_steps", 1), "SAMPLE_CFG": cfg,
            "SAMPLE_NEGATIVE": values.get("sample_negative", "").strip()}

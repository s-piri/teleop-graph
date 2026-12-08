"""面板消息的中英双语(只用标准库)。

Msg 是带英文版的 str: 代码里照常当中文字符串用(写日志、存 meta.json、拼接都得到中文),
发给网页时 server._json 调 with_en(), 把每个值为 Msg 的字段 k 旁边补一个 k_en,
面板按所选语言取 k_en 或 k(老页面只认 k, 不受影响)。

    return False, Msg("已在运行", "Already running")
    {"reason": Msg(f"{a}丢了 {n} 帧", f"{a_en} dropped {n} frames")}

注意: f-string / "+" 拼接会把 Msg 变回普通 str(只剩中文); 要双语就整体再包一层 Msg。
"""
from __future__ import annotations


class Msg(str):
    """中文为值、.en 为英文的字符串。"""

    def __new__(cls, zh: str, en: str):
        s = super().__new__(cls, zh)
        s.en = en
        return s


def en(s) -> str:
    """s 的英文版; 普通 str 原样返回。"""
    return getattr(s, "en", s)


def with_en(obj):
    """递归复制 dict / list, 给每个值为 Msg 的键 k 补一个 k_en(已有 k_en 的不覆盖)。"""
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            out[k] = with_en(v)
            if isinstance(v, Msg) and f"{k}_en" not in obj:
                out[f"{k}_en"] = v.en
        return out
    if isinstance(obj, (list, tuple)):
        return [with_en(v) for v in obj]
    return obj

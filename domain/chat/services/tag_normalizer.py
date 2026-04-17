from __future__ import annotations

import json
import re


_TAG_LINE_PATTERN = re.compile(r"(?:Tag|Tags)\s*[:：]\s*(.+)$", re.IGNORECASE | re.MULTILINE)
_SPLIT_PATTERN = re.compile(r"[,，、;；|｜]")
_TRIM_CHARS = " \t\"'`“”‘’。.·"


class TagNormalizer:
    """把各种格式的 Tag 段解析为 list[str]，并回写标准 `Tag: a, b, c` 行。

    兼容格式:
      Tag: 科技, 生活
      Tag: [科技, 生活]
      Tag: list[科技, 生活]
      Tag: ["科技", "生活"]
      Tag: 科技，生活、娱乐
      Tags: 科技 | 生活
      最后一行单独 `list[科技, 生活]` 也能被识别
    """

    def __init__(self, max_tags: int = 20, max_len_per_tag: int = 48) -> None:
        self.max_tags = max_tags
        self.max_len_per_tag = max_len_per_tag

    def parse(self, content: str) -> list[str]:
        if not content:
            return []

        raw_candidates: list[str] = []

        # 1) Tag:/Tags: 行（整段扫描）
        for match in _TAG_LINE_PATTERN.finditer(content):
            raw_candidates.append(match.group(1).strip())

        # 2) 最后一行如果直接是 list[...] / [...] 也当作 tag 行
        last_line = content.strip().splitlines()[-1].strip() if content.strip() else ""
        if last_line and not raw_candidates:
            if self._looks_like_list_payload(last_line):
                raw_candidates.append(last_line)

        if not raw_candidates:
            return []

        out: list[str] = []
        seen: set[str] = set()
        for raw in raw_candidates:
            tags = self._parse_payload(raw)
            for t in tags:
                key = t.lower()
                if key in seen or not t:
                    continue
                seen.add(key)
                out.append(t)
                if len(out) >= self.max_tags:
                    return out
        return out

    @staticmethod
    def format_tag_line(tags: list[str]) -> str:
        """生成标准 Tag 行: `Tag: a, b, c`"""
        cleaned = [t.strip() for t in tags if t and t.strip()]
        return "Tag: " + ", ".join(cleaned) if cleaned else ""

    @staticmethod
    def format_list_line(tags: list[str]) -> str:
        """生成 list[...] 语义行: `Tag: list[a, b, c]`"""
        cleaned = [t.strip() for t in tags if t and t.strip()]
        return "Tag: list[" + ", ".join(cleaned) + "]" if cleaned else ""

    def inject_tag_line(self, content: str, tags: list[str]) -> str:
        """若内容里没有合规 Tag 行，则在末尾补一行标准 Tag。"""
        existing = self.parse(content)
        if existing:
            return content
        line = self.format_tag_line(tags)
        if not line:
            return content
        suffix = "" if content.endswith("\n") else "\n"
        return f"{content}{suffix}{line}\n"

    # ------------------------------------------------------------------
    @staticmethod
    def _looks_like_list_payload(line: str) -> bool:
        stripped = line.strip()
        if stripped.startswith("list[") and stripped.endswith("]"):
            return True
        if stripped.startswith("[") and stripped.endswith("]"):
            return True
        return False

    def _parse_payload(self, payload: str) -> list[str]:
        if not payload:
            return []
        text = payload.strip()

        # 去掉 list[...] / [...] 外壳
        if text.lower().startswith("list"):
            inner = text[4:].strip()
            if inner.startswith("[") and inner.endswith("]"):
                text = inner[1:-1]
        elif text.startswith("[") and text.endswith("]"):
            # 尝试按 JSON 解析
            try:
                data = json.loads(text)
                if isinstance(data, list):
                    return [self._clean_tag(str(x)) for x in data if self._clean_tag(str(x))]
            except Exception:
                pass
            text = text[1:-1]

        parts = _SPLIT_PATTERN.split(text)
        return [self._clean_tag(p) for p in parts if self._clean_tag(p)]

    def _clean_tag(self, raw: str) -> str:
        if raw is None:
            return ""
        cleaned = raw.strip().strip(_TRIM_CHARS).strip()
        # 再裁一次（防止内部空白/引号）
        cleaned = re.sub(r"\s+", " ", cleaned)
        if len(cleaned) > self.max_len_per_tag:
            cleaned = cleaned[: self.max_len_per_tag]
        return cleaned


__all__ = ["TagNormalizer"]

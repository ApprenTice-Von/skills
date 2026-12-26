from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

from markdown_it import MarkdownIt
from markdown_it.rules_inline import image as _md_image
from markdown_it.rules_inline import link as _md_link
from markdown_it.rules_inline.state_inline import StateInline

Severity = Literal["error", "warning"]


@dataclass(frozen=True)
class Issue:
    path: str
    line: int
    column: int
    severity: Severity
    rule: str
    message: str
    snippet: str


CJK_CHAR = r"\u4e00-\u9fff\u3400-\u4dbf"
# Placeholders preserve column offsets while distinguishing inline content from structural syntax.
STRUCTURAL_PLACEHOLDER = "\u0000"
CONTENT_PLACEHOLDER = "\u0001"

# Rules checked on prose text (after masking code, math, links/URLs, HTML).
SPACE_CJK_LATIN_RE = re.compile(
    rf"(?P<left>[{CJK_CHAR}])(?P<right>[A-Za-z0-9])"
    rf"|(?P<left2>[A-Za-z0-9])(?P<right2>[{CJK_CHAR}])"
)
DEGREE_PERCENT_SPACE_RE = re.compile(r"(\d)\s+([°%])")
FULLWIDTH_PUNCT = "，。！？；：、（）《》「」『』"
FULLWIDTH_SPACE_BEFORE_RE = re.compile(rf"(?<=\S)[ \t]+([{re.escape(FULLWIDTH_PUNCT)}])")
FULLWIDTH_SPACE_AFTER_RE = re.compile(rf"([{re.escape(FULLWIDTH_PUNCT)}])[ \t]+(?=\S)")

FORBIDDEN_PUNCT_MAP: dict[str, str] = {
    "\u201c": "「",
    "\u201d": "」",
    "\u2018": "『",
    "\u2019": "』",
    "【": "[",
    "】": "]",
    "\u3000": " ",
}
FORBIDDEN_PUNCT_RE = re.compile("[" + "".join(re.escape(k) for k in FORBIDDEN_PUNCT_MAP) + "]")

# Half-width punctuation directly adjacent to CJK characters (conservative to avoid false positives).
HALFWIDTH_PUNCT_IN_CJK_RE = re.compile(rf"(?<=[{CJK_CHAR}])([,;!?()])|([,;!?()])(?=[{CJK_CHAR}])")

# Reference link definition: [label]: target
REF_DEF_RE = re.compile(
    r"^[ ]{0,3}\[(?P<label>[^\]\n]+)\]:[ \t]*(?P<target><[^>\n]+>|\S+)(?:[ \t]+.*)?$"
)

# URLs & HTML tags to mask before prose checks.
URL_RE = re.compile(r"https?://[^\s<>)\]]+")
BARE_URL_TAIL_RE = re.compile(r"://[^\s<>)\]]+")
HTML_TAG_RE = re.compile(r"</?[A-Za-z][A-Za-z0-9-]*(?:\s+[^<>]*)?/?>")

PROPER_NOUNS: dict[str, str] = {
    "github": "GitHub",
    "gitlab": "GitLab",
    "chatgpt": "ChatGPT",
    "openai": "OpenAI",
    "typescript": "TypeScript",
    "javascript": "JavaScript",
    "markdown": "Markdown",
    "pytorch": "PyTorch",
    "tensorflow": "TensorFlow",
    "macos": "macOS",
    "ios": "iOS",
    "nodejs": "Node.js",
    "node.js": "Node.js",
    "vscode": "VS Code",
    "bilibili": "Bilibili",
    "youtube": "YouTube",
    "google": "Google",
    "python": "Python",
}

# Only flag clearly wrong casing forms when the exact token is not already canonical.
# Allow internal dots (e.g. Node.js, github.com) while allowing sentence-ending periods (e.g. github.).
PROPER_NOUN_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_./-])([A-Za-z][A-Za-z0-9]*(?:\.[A-Za-z0-9]+)*)"
    r"(?![A-Za-z0-9_/-]|\.[A-Za-z0-9_/-])"
)

UNIDIOMATIC_ABBR: dict[str, tuple[str, Severity]] = {
    "Ts": ("TypeScript", "warning"),
    "h5": ("HTML5", "warning"),
    "H5": ("HTML5", "warning"),
}

TABLE_SEP_CELL_RE = re.compile(r"^:?-{3,}:?$")


def _frontmatter_end(lines: list[str]) -> int:
    if not lines or lines[0].strip() != "---":
        return 0
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            return idx + 1
    return 0


def _collect_fenced_lines(
    lines: list[str], offset: int, display_path: str
) -> tuple[set[int], list[Issue]]:
    """Return 1-based line numbers inside fenced code blocks and any unclosed fence issues."""
    parser = MarkdownIt()
    body = lines[offset:]
    fenced_lines: set[int] = set()
    issues: list[Issue] = []

    for token in parser.parse("\n".join(body) + "\n"):
        if token.type != "fence" or token.map is None:
            continue
        start, end = token.map
        for line_no in range(start + offset + 1, end + offset + 1):
            fenced_lines.add(line_no)
        if end - start != token.content.count("\n") + 2:
            issues.append(
                Issue(
                    path=display_path,
                    line=start + offset + 1,
                    column=1,
                    severity="error",
                    rule="unclosed-code-fence",
                    message="围栏代码块未闭合",
                    snippet=lines[start + offset].strip(),
                )
            )
    return fenced_lines, issues


def _is_unescaped(text: str, index: int) -> bool:
    backslashes = 0
    pos = index - 1
    while pos >= 0 and text[pos] == "\\":
        backslashes += 1
        pos -= 1
    return backslashes % 2 == 0


def _find_unescaped_double_dollars(text: str) -> list[int]:
    positions: list[int] = []
    i = 0
    n = len(text)
    while i + 1 < n:
        if text[i] == "$" and text[i + 1] == "$" and _is_unescaped(text, i):
            positions.append(i)
            i += 2
            continue
        i += 1
    return positions


def _collect_display_math_lines(lines: list[str], fenced_lines: set[int], offset: int) -> set[int]:
    """Return 1-based line numbers occupied purely by $$ ... $$ display math blocks."""
    math_lines: set[int] = set()
    in_block = False
    for idx in range(offset, len(lines)):
        line_no = idx + 1
        if line_no in fenced_lines:
            continue
        stripped = lines[idx].strip()
        if in_block:
            math_lines.add(line_no)
            if stripped == "$$" or (
                stripped.endswith("$$") and _is_unescaped(stripped, len(stripped) - 2)
            ):
                in_block = False
            continue
        if stripped.startswith("$$"):
            positions = _find_unescaped_double_dollars(stripped)
            if len(positions) == 1:
                math_lines.add(line_no)
                in_block = True
            elif len(positions) == 2 and positions[1] + 2 == len(stripped):
                math_lines.add(line_no)
            elif len(positions) % 2 == 1:
                in_block = True
    return math_lines


def _split_table_row(line: str) -> list[str]:
    """Split a Markdown table row into cells, ignoring escaped pipes and pipes inside inline code."""
    s = line.strip().removeprefix("|")
    if s.endswith("|") and not s.endswith(r"\|"):
        s = s[:-1]

    cells: list[str] = []
    buf: list[str] = []
    in_code = False
    code_ticks = 0
    i = 0
    while i < len(s):
        ch = s[i]
        if ch == "\\" and not in_code and i + 1 < len(s):
            buf.append(ch)
            buf.append(s[i + 1])
            i += 2
            continue
        if ch == "`":
            j = i
            while j < len(s) and s[j] == "`":
                j += 1
            ticks = j - i
            if not in_code:
                in_code = True
                code_ticks = ticks
            elif ticks == code_ticks:
                in_code = False
                code_ticks = 0
            buf.append(s[i:j])
            i = j
            continue
        if ch == "|" and not in_code:
            cells.append("".join(buf).strip())
            buf = []
            i += 1
            continue
        buf.append(ch)
        i += 1
    cells.append("".join(buf).strip())
    return cells


def _is_table_separator(line: str) -> bool:
    if "|" not in line:
        return False
    cells = _split_table_row(line)
    if not cells:
        return False
    return all(bool(TABLE_SEP_CELL_RE.match(cell)) for cell in cells)


def _check_tables(
    lines: list[str], skip_lines: set[int], offset: int, display_path: str
) -> list[Issue]:
    issues: list[Issue] = []
    i = offset
    while i + 1 < len(lines):
        line_no = i + 1
        if line_no in skip_lines or (line_no + 1) in skip_lines:
            i += 1
            continue
        if "|" in lines[i] and _is_table_separator(lines[i + 1]):
            header_cols = len(_split_table_row(lines[i]))
            sep_cols = len(_split_table_row(lines[i + 1]))
            if sep_cols != header_cols:
                issues.append(
                    Issue(
                        path=display_path,
                        line=i + 2,
                        column=1,
                        severity="error",
                        rule="table-column-mismatch",
                        message=f"表格分隔行列数 ({sep_cols}) 与表头列数 ({header_cols}) 不一致",
                        snippet=lines[i + 1].strip(),
                    )
                )
            j = i + 2
            while (
                j < len(lines)
                and (j + 1) not in skip_lines
                and "|" in lines[j]
                and lines[j].strip()
            ):
                row_cols = len(_split_table_row(lines[j]))
                if row_cols != header_cols:
                    issues.append(
                        Issue(
                            path=display_path,
                            line=j + 1,
                            column=1,
                            severity="error",
                            rule="table-column-mismatch",
                            message=f"表格数据行列数 ({row_cols}) 与表头列数 ({header_cols}) 不一致",
                            snippet=lines[j].strip(),
                        )
                    )
                j += 1
            i = j
            continue
        i += 1
    return issues


def _mask_inline_code(line: str) -> str:
    """Replace inline code spans with content placeholders of equal length so column offsets stay exact."""
    chars = list(line)
    i = 0
    n = len(line)
    while i < n:
        if line[i] == "\\" and i + 1 < n:
            i += 2
            continue
        if line[i] == "`":
            j = i
            while j < n and line[j] == "`":
                j += 1
            ticks = j - i
            close_pos = line.find("`" * ticks, j)
            while close_pos != -1:
                after = close_pos + ticks
                if (close_pos == 0 or line[close_pos - 1] != "`") and (
                    after == n or line[after] != "`"
                ):
                    break
                close_pos = line.find("`" * ticks, after)
            if close_pos != -1:
                end = close_pos + ticks
                for k in range(i, end):
                    chars[k] = CONTENT_PLACEHOLDER
                i = end
                continue
            i = j
            continue
        i += 1
    return "".join(chars)


def _is_likely_currency(line: str, start: int, end: int) -> bool:
    """Heuristic to avoid flagging two currency amounts like '$100 and $200' as inline math."""
    body = line[start + 1 : end - 1]
    if not body:
        return True
    # Currency usually starts with digits followed by space and prose words.
    return bool(re.match(r"^\d+(?:[.,]\d+)?\s+\S", body))


@dataclass(frozen=True)
class _InlineLinkSpan:
    paren_start: int
    paren_end: int
    dest_start: int
    dest_end: int
    raw_dest: str


@dataclass(frozen=True)
class _MathSpan:
    start: int
    end: int
    body: str
    is_display: bool


def _parse_unbracketed_spaced_target(
    src: str, open_paren: int, dest_start: int, maximum: int
) -> _InlineLinkSpan | None:
    """Recover unbracketed inline targets containing spaces (e.g. `![图](./a b.png)`)."""
    if dest_start >= maximum or src[dest_start] == "<":
        return None
    pos = dest_start
    level = 0
    while pos < maximum:
        ch = src[pos]
        if ch == "\\" and pos + 1 < maximum:
            pos += 2
            continue
        if ch in ("\n", "<", ">"):
            return None
        if ch == "(":
            level += 1
        elif ch == ")":
            if level == 0:
                break
            level -= 1
        pos += 1
    else:
        return None

    close_paren = pos
    inner = src[dest_start:close_paren].rstrip(" \t")
    if not inner:
        return None
    quote_match = re.search(r"""\s+(["'][^"']*["']|\([^)]*\))\s*$""", inner)
    dest = inner[: quote_match.start()].rstrip(" \t") if quote_match else inner
    if not dest:
        return None
    return _InlineLinkSpan(
        paren_start=open_paren,
        paren_end=close_paren + 1,
        dest_start=dest_start,
        dest_end=dest_start + len(dest),
        raw_dest=dest,
    )


def _parse_inline_link_target(state: StateInline, open_paren: int) -> _InlineLinkSpan | None:
    """Parse `(destination [title])` from `open_paren` using MarkdownIt helpers."""
    src = state.src
    maximum = state.posMax
    pos = open_paren + 1
    while pos < maximum and src[pos] in (" ", "\t"):
        pos += 1
    if pos >= maximum:
        return None
    if src[pos] == ")":
        return _InlineLinkSpan(
            paren_start=open_paren,
            paren_end=pos + 1,
            dest_start=pos,
            dest_end=pos,
            raw_dest="",
        )

    dest_start = pos
    dest_res = state.md.helpers.parseLinkDestination(src, dest_start, maximum)
    if dest_res.ok:
        dest_end = dest_res.pos
        pos = dest_end
        space_start = pos
        while pos < maximum and src[pos] in (" ", "\t"):
            pos += 1
        if pos < maximum and pos != space_start:
            title_res = state.md.helpers.parseLinkTitle(src, pos, maximum)
            if title_res.ok:
                pos = title_res.pos
                while pos < maximum and src[pos] in (" ", "\t"):
                    pos += 1
        if pos < maximum and src[pos] == ")":
            return _InlineLinkSpan(
                paren_start=open_paren,
                paren_end=pos + 1,
                dest_start=dest_start,
                dest_end=dest_end,
                raw_dest=src[dest_start:dest_end],
            )

    return _parse_unbracketed_spaced_target(src, open_paren, dest_start, maximum)


def _bare_url_rule(state: StateInline, silent: bool) -> bool:
    """Consume bare http(s)://... URLs before math scanning so `$` in URLs cannot open math."""
    pos = state.pos
    src = state.src
    if src[pos] != ":" or not src.startswith("://", pos):
        return False

    scheme_start = -1
    if pos >= 5 and src[pos - 5 : pos] == "https":
        scheme_start = pos - 5
    elif pos >= 4 and src[pos - 4 : pos] == "http":
        scheme_start = pos - 4
    else:
        return False

    if scheme_start > 0:
        prev = src[scheme_start - 1]
        if prev.isascii() and (prev.isalnum() or prev == "_"):
            return False

    match = BARE_URL_TAIL_RE.match(src, pos, state.posMax)
    if match is None:
        return False
    state.pos = match.end()
    return True


def _inline_math_rule(state: StateInline, silent: bool) -> bool:
    """Parse `$...$` and inline `$$...$$` left-to-right so math and links never interfere."""
    pos = state.pos
    src = state.src
    maximum = state.posMax
    if src[pos] != "$" or not _is_unescaped(src, pos):
        return False

    base = state.env.get("base_offset", 0)

    # Inline single-line display math `$$...$$`
    if pos + 1 < maximum and src[pos + 1] == "$":
        search = pos + 2
        while search + 1 < maximum:
            close_pos = src.find("$$", search, maximum)
            if close_pos == -1:
                return False
            if _is_unescaped(src, close_pos):
                if close_pos == pos + 2:
                    return False
                body = src[pos + 2 : close_pos]
                if not silent:
                    state.env["math_spans"].append(
                        _MathSpan(
                            start=base + pos,
                            end=base + close_pos + 2,
                            body=body,
                            is_display=True,
                        )
                    )
                state.pos = close_pos + 2
                return True
            search = close_pos + 2
        return False

    # Single-dollar inline math `$...$`
    search = pos + 1
    while search < maximum:
        close_pos = src.find("$", search, maximum)
        if close_pos == -1:
            return False
        if not _is_unescaped(src, close_pos):
            search = close_pos + 1
            continue
        if close_pos + 1 < maximum and src[close_pos + 1] == "$":
            # Adjacent `$$` cannot close a single-dollar span.
            return False
        end = close_pos + 1
        if close_pos == pos + 1 or _is_likely_currency(src, pos, end):
            return False
        body = src[pos + 1 : close_pos]
        if not silent:
            state.env["math_spans"].append(
                _MathSpan(
                    start=base + pos,
                    end=base + end,
                    body=body,
                    is_display=False,
                )
            )
        state.pos = end
        return True
    return False


def _inline_link_rule(state: StateInline, silent: bool) -> bool:
    if state.src[state.pos] != "[":
        return False
    label_start = state.pos + 1
    label_end = state.md.helpers.parseLinkLabel(state, state.pos, True)
    if label_end >= 0 and label_end + 1 < state.posMax and state.src[label_end + 1] == "(":
        span = _parse_inline_link_target(state, label_end + 1)
        if span is not None:
            if not silent:
                base = state.env.get("base_offset", 0)
                state.env["inline_links"].append(
                    _InlineLinkSpan(
                        paren_start=base + span.paren_start,
                        paren_end=base + span.paren_end,
                        dest_start=base + span.dest_start,
                        dest_end=base + span.dest_end,
                        raw_dest=span.raw_dest,
                    )
                )
                old_max = state.posMax
                state.pos = label_start
                state.posMax = label_end
                state.linkLevel += 1
                state.md.inline.tokenize(state)
                state.linkLevel -= 1
                state.posMax = old_max
            state.pos = span.paren_end
            return True
    return _md_link(state, silent)


def _inline_image_rule(state: StateInline, silent: bool) -> bool:
    if (
        state.src[state.pos] != "!"
        or state.pos + 1 >= state.posMax
        or state.src[state.pos + 1] != "["
    ):
        return False
    label_start = state.pos + 2
    label_end = state.md.helpers.parseLinkLabel(state, state.pos + 1, False)
    if label_end >= 0 and label_end + 1 < state.posMax and state.src[label_end + 1] == "(":
        span = _parse_inline_link_target(state, label_end + 1)
        if span is not None:
            if not silent:
                base = state.env.get("base_offset", 0)
                state.env["inline_links"].append(
                    _InlineLinkSpan(
                        paren_start=base + span.paren_start,
                        paren_end=base + span.paren_end,
                        dest_start=base + span.dest_start,
                        dest_end=base + span.dest_end,
                        raw_dest=span.raw_dest,
                    )
                )
                nested_env = {
                    "inline_links": state.env["inline_links"],
                    "math_spans": state.env["math_spans"],
                    "base_offset": base + label_start,
                }
                state.md.inline.parse(state.src[label_start:label_end], state.md, nested_env, [])
            state.pos = span.paren_end
            return True
    return _md_image(state, silent)


def _build_inline_parser() -> MarkdownIt:
    parser = MarkdownIt()
    parser.inline.ruler.after("backticks", "bare_url", _bare_url_rule)
    parser.inline.ruler.after("bare_url", "math_inline", _inline_math_rule)
    parser.inline.ruler.at("link", _inline_link_rule)
    parser.inline.ruler.at("image", _inline_image_rule)
    return parser


_INLINE_PARSER = _build_inline_parser()


def _extract_inline_spans(line: str) -> tuple[list[_InlineLinkSpan], list[_MathSpan]]:
    env: dict[str, object] = {"inline_links": [], "math_spans": [], "base_offset": 0}
    _INLINE_PARSER.parseInline(line, env)
    links = env["inline_links"]
    math_spans = env["math_spans"]
    assert isinstance(links, list)
    assert isinstance(math_spans, list)
    links.sort(key=lambda item: item.paren_start)
    math_spans.sort(key=lambda item: item.start)
    return links, math_spans


def _check_line(line: str, line_no: int, display_path: str) -> list[Issue]:
    issues: list[Issue] = []

    # Step 1: mask inline code spans (preserving string length & column offsets).
    no_code = _mask_inline_code(line)

    # Step 2: check reference definition link target angle brackets.
    ref_match = REF_DEF_RE.match(no_code)
    if ref_match:
        target = ref_match.group("target")
        if not (target.startswith("<") and target.endswith(">")):
            col = ref_match.start("target") + 1
            issues.append(
                Issue(
                    path=display_path,
                    line=line_no,
                    column=col,
                    severity="error",
                    rule="link-angle-brackets",
                    message="引用链接目标未使用尖括号包围",
                    snippet=f"{target} → <{target}>",
                )
            )
        return issues

    # Step 3: parse inline links/images and math spans together in a single left-to-right pass
    # so `$dp[i](j)$` is never misparsed as a link, `$` inside URLs/link targets cannot open math,
    # and math inside link/image labels is still checked and masked.
    link_spans, math_spans = _extract_inline_spans(line)
    masked_chars = list(no_code)

    for span in link_spans:
        dest = span.raw_dest
        if dest and not (dest.startswith("<") and dest.endswith(">")):
            col = span.dest_start + 1
            issues.append(
                Issue(
                    path=display_path,
                    line=line_no,
                    column=col,
                    severity="error",
                    rule="link-angle-brackets",
                    message="Markdown 链接目标未使用尖括号包围",
                    snippet=f"({dest}) → (<{dest}>)",
                )
            )
        # Mask the `(inner)` part so URLs / file paths inside links are not checked as prose.
        for k in range(span.paren_start, span.paren_end):
            masked_chars[k] = CONTENT_PLACEHOLDER

    for mspan in math_spans:
        if not mspan.is_display and (
            mspan.body.startswith((" ", "\t")) or mspan.body.endswith((" ", "\t"))
        ):
            issues.append(
                Issue(
                    path=display_path,
                    line=line_no,
                    column=mspan.start + 1,
                    severity="error",
                    rule="math-delimiter-space",
                    message="行内公式定界符 `$` 与公式内容之间不得有空格",
                    snippet=f"${mspan.body}$ → ${mspan.body.strip()}$",
                )
            )
        for k in range(mspan.start, mspan.end):
            masked_chars[k] = CONTENT_PLACEHOLDER

    prose = "".join(masked_chars)

    # Step 5: mask bare URLs (content) and HTML tags (structural).
    # Mask HTML tags after URLs so tags containing URL attributes remain structural placeholders.
    prose_chars = list(prose)
    for m in URL_RE.finditer(prose):
        for k in range(m.start(), m.end()):
            prose_chars[k] = CONTENT_PLACEHOLDER
    for m in HTML_TAG_RE.finditer(prose):
        for k in range(m.start(), m.end()):
            prose_chars[k] = STRUCTURAL_PLACEHOLDER
    prose = "".join(prose_chars)

    # Step 6: forbidden punctuation & full-width space.
    for m in FORBIDDEN_PUNCT_RE.finditer(prose):
        ch = m.group(0)
        replacement = FORBIDDEN_PUNCT_MAP[ch]
        label = "全角空格" if ch == "\u3000" else f"「{ch}」"
        target_label = "半角空格" if replacement == " " else f"「{replacement}」"
        issues.append(
            Issue(
                path=display_path,
                line=line_no,
                column=m.start() + 1,
                severity="error",
                rule="forbidden-punctuation",
                message=f"不应使用{label}，建议改用{target_label}",
                snippet=_excerpt(line, m.start(), m.end()),
            )
        )

    # Step 7: CJK <-> Latin/digit spacing.
    for m in SPACE_CJK_LATIN_RE.finditer(prose):
        left = m.group("left") or m.group("left2")
        right = m.group("right") or m.group("right2")
        issues.append(
            Issue(
                path=display_path,
                line=line_no,
                column=m.start() + 1,
                severity="error",
                rule="space-cjk-latin",
                message="中英文或中文与数字之间缺少空格",
                snippet=f"「{left}{right}」→「{left} {right}」",
            )
        )

    # Step 8: degree / percent should not have space after digit.
    for m in DEGREE_PERCENT_SPACE_RE.finditer(prose):
        issues.append(
            Issue(
                path=display_path,
                line=line_no,
                column=m.start() + 1,
                severity="error",
                rule="no-space-degree-percent",
                message="数字与度数或百分比符号之间不应加空格",
                snippet=f"「{m.group(0)}」→「{m.group(1)}{m.group(2)}」",
            )
        )

    # Step 9: no spaces adjacent to full-width punctuation.
    # Strip Markdown structural prefixes (list markers, headings, blockquotes) before checking.
    prefix_match = re.match(r"^[ \t]*(?:[>#*+-]+[ \t]+|\d+\.[ \t]+)+", prose)
    prefix_len = prefix_match.end() if prefix_match else 0
    body_for_fw = (STRUCTURAL_PLACEHOLDER * prefix_len) + prose[prefix_len:]

    for m in FULLWIDTH_SPACE_BEFORE_RE.finditer(body_for_fw):
        # Skip only structural boundaries (leading Markdown prefixes, HTML tags, table pipes).
        prev_idx = m.start() - 1
        if prev_idx >= 0 and body_for_fw[prev_idx] in (STRUCTURAL_PLACEHOLDER, "|"):
            continue
        issues.append(
            Issue(
                path=display_path,
                line=line_no,
                column=m.start() + 1,
                severity="error",
                rule="no-space-fullwidth",
                message="全角标点前不应有空格",
                snippet=_excerpt(line, m.start(), m.end()),
            )
        )
    for m in FULLWIDTH_SPACE_AFTER_RE.finditer(body_for_fw):
        next_idx = m.end()
        if next_idx < len(body_for_fw) and body_for_fw[next_idx] in (STRUCTURAL_PLACEHOLDER, "|"):
            continue
        issues.append(
            Issue(
                path=display_path,
                line=line_no,
                column=m.start() + 1,
                severity="error",
                rule="no-space-fullwidth",
                message="全角标点后不应有空格",
                snippet=_excerpt(line, m.start(), m.end()),
            )
        )

    # Step 10: half-width punctuation directly adjacent to CJK characters.
    for m in HALFWIDTH_PUNCT_IN_CJK_RE.finditer(prose):
        punct = m.group(1) or m.group(2)
        issues.append(
            Issue(
                path=display_path,
                line=line_no,
                column=m.start() + 1,
                severity="error",
                rule="halfwidth-punct-in-cjk",
                message=f"中文语境中误用半角标点 `{punct}`",
                snippet=_excerpt(line, m.start(), m.end()),
            )
        )

    # Step 11: proper noun casing & unidiomatic abbreviations.
    for m in PROPER_NOUN_TOKEN_RE.finditer(prose):
        token = m.group(1)
        lower = token.lower()
        if lower in PROPER_NOUNS and token != PROPER_NOUNS[lower]:
            issues.append(
                Issue(
                    path=display_path,
                    line=line_no,
                    column=m.start() + 1,
                    severity="error",
                    rule="proper-noun-case",
                    message=f"专有名词大小写不规范: `{token}` → `{PROPER_NOUNS[lower]}`",
                    snippet=token,
                )
            )
        elif token in UNIDIOMATIC_ABBR:
            expected, sev = UNIDIOMATIC_ABBR[token]
            issues.append(
                Issue(
                    path=display_path,
                    line=line_no,
                    column=m.start() + 1,
                    severity=sev,
                    rule="unidiomatic-abbr",
                    message=f"疑似不地道缩写 `{token}`，如指代 {expected} 请改为 `{expected}`",
                    snippet=token,
                )
            )

    return issues


def _excerpt(line: str, start: int, end: int, radius: int = 8) -> str:
    lo = max(0, start - radius)
    hi = min(len(line), end + radius)
    return line[lo:hi].strip()


def check_text(text: str, display_path: str = "<stdin>") -> list[Issue]:
    lines = text.splitlines()
    offset = _frontmatter_end(lines)
    fenced_lines, issues = _collect_fenced_lines(lines, offset, display_path)
    math_lines = _collect_display_math_lines(lines, fenced_lines, offset)
    skip_lines = fenced_lines | math_lines

    issues.extend(_check_tables(lines, skip_lines, offset, display_path))

    for idx in range(offset, len(lines)):
        line_no = idx + 1
        if line_no in skip_lines:
            continue
        issues.extend(_check_line(lines[idx], line_no, display_path))

    issues.sort(key=lambda item: (item.line, item.column, item.rule))
    return issues


def check_file(path: Path) -> list[Issue]:
    text = path.read_text(encoding="utf-8")
    return check_text(text, display_path=path.as_posix())


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="check_format",
        description="对 Markdown 文章执行确定性格式检查（只报告问题，不修改文件）。",
    )
    parser.add_argument(
        "paths",
        nargs="+",
        help="要检查的 Markdown 文件路径（传 `-` 从 stdin 读取）。",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="以 JSON 格式输出检查结果。",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    all_issues: list[Issue] = []
    file_count = 0

    for raw_path in args.paths:
        if raw_path == "-":
            content = sys.stdin.read()
            all_issues.extend(check_text(content, display_path="<stdin>"))
            file_count += 1
            continue

        file_path = Path(raw_path)
        if not file_path.is_file():
            print(f"Error: file not found: {raw_path}", file=sys.stderr)
            return 2
        try:
            all_issues.extend(check_file(file_path))
        except (OSError, UnicodeDecodeError) as exc:
            print(f"Error: failed to read {raw_path}: {exc}", file=sys.stderr)
            return 2
        file_count += 1

    errors = sum(1 for item in all_issues if item.severity == "error")
    warnings = sum(1 for item in all_issues if item.severity == "warning")

    if args.as_json:
        payload = {
            "files_checked": file_count,
            "errors": errors,
            "warnings": warnings,
            "issues": [asdict(item) for item in all_issues],
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        for item in all_issues:
            print(
                f"{item.path}:{item.line}:{item.column} [{item.severity}] "
                f"{item.rule}: {item.message} ({item.snippet})"
            )
        print(f"Checked {file_count} file(s): {errors} error(s), {warnings} warning(s)")

    return 1 if errors > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())

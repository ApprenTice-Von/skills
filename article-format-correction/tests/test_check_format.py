from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.check_format import check_text, main


def test_clean_document_passes() -> None:
    doc = """---
title: 示例文章
---

# 使用 Python 进行测试

在 2026 年，我们在 GitHub 上使用 Markdown 记录了 15% 的提升和 90° 的旋转。

中文句子使用「引号」和『嵌套引号』，以及 [方括号]。

参考 [示例](<https://example.com/a b.png>) 和图片 ![图](<./fig 1.png>)。

时间复杂度为 $O(n \\log n)$，展开如下：

$$
dp_i = dp_{i-1} + dp_{i-2}
$$

| 列一 | 列二 |
| --- | --- |
| 值 1 | `a|b` |

```python
# 代码块内不做排版检查: 使用Python和“引号”和$ x $
url = "https://github.com/example"
```

[ref]: <https://example.com>
"""
    assert check_text(doc) == []


def test_space_cjk_latin_and_degree_percent() -> None:
    issues = check_text("使用Python处理100个文件，提升 15 % 和 90 °。")
    rules = [i.rule for i in issues]
    assert rules.count("space-cjk-latin") == 4
    assert rules.count("no-space-degree-percent") == 2


def test_fullwidth_and_forbidden_punctuation() -> None:
    issues = check_text("这里有“引号”、【括号】、全角\u3000空格， 以及多余空格 。")
    rules = [i.rule for i in issues]
    assert rules.count("forbidden-punctuation") == 5
    assert rules.count("no-space-fullwidth") == 2


def test_fullwidth_spacing_flags_inline_content_and_exempts_structure() -> None:
    bad_doc = """`Python` 。
「 `Python` 」
$x$ ， $y$
[示例](<https://example.com>) 。
![图](<./fig.png>) 。
参考 https://example.com 。
见： https://example.com
"""
    issues = check_text(bad_doc)
    assert [(i.line, i.rule) for i in issues] == [
        (1, "no-space-fullwidth"),
        (2, "no-space-fullwidth"),
        (2, "no-space-fullwidth"),
        (3, "no-space-fullwidth"),
        (3, "no-space-fullwidth"),
        (4, "no-space-fullwidth"),
        (5, "no-space-fullwidth"),
        (6, "no-space-fullwidth"),
        (7, "no-space-fullwidth"),
    ]

    clean_doc = """# 「标题」

- 「列表项」
> 「引用」
1. 「有序条目」

| 列一 | 列二 |
| --- | --- |
| 「值」 | `Python`。 |

<span> 「标签内容」 </span>
<a href="https://example.com"> 「链接」 </a>
「`Python`」、$x$，$y$、[示例](<https://example.com>)。
"""
    assert check_text(clean_doc) == []


def test_halfwidth_punct_in_cjk() -> None:
    issues = check_text("第一项,第二项;第三项!还有(括号)和英文句 Hello, world.")
    rules = [i.rule for i in issues]
    assert rules.count("halfwidth-punct-in-cjk") == 5


def test_link_angle_brackets_inline_image_and_ref() -> None:
    doc = """[示例](https://example.com)
![图](./a b.png)
[ref]: https://example.com/ref
"""
    issues = check_text(doc)
    assert [i.rule for i in issues] == [
        "link-angle-brackets",
        "link-angle-brackets",
        "link-angle-brackets",
    ]


def test_link_angle_brackets_handles_parens_and_escaped_brackets() -> None:
    clean_doc = """参考 [link](<https://example.com/a(b)c>) 与 ![图](<https://example.com/a(b)c.png> "a ) title")。
转义示例 \\[literal](example) 和 \\[literal](https://example.com/a(b)c) 不应误报。
[ref]: <./a b.png>
"""
    assert check_text(clean_doc) == []

    bad_doc = """\\\\[real](https://example.com/a(b)c)
[![图](./a b.png)](<https://example.com>)
"""
    issues = check_text(bad_doc)
    assert [(i.line, i.rule, i.snippet) for i in issues] == [
        (
            1,
            "link-angle-brackets",
            "(https://example.com/a(b)c) → (<https://example.com/a(b)c>)",
        ),
        (
            2,
            "link-angle-brackets",
            "(./a b.png) → (<./a b.png>)",
        ),
    ]


def test_inline_math_links_and_dollar_urls_do_not_interfere() -> None:
    clean_doc = """状态转移为 $dp[i](j) = dp[i-1](k)$，不应误报链接。
参考 [链接一](<https://example.com/$1>) 和 [链接二](<https://example.com/$2>) 以及 [公式 $dp[i](j)$](<https://example.com/$3>)。
裸链接 https://example.com/$1 和参考https://example.com/$2 也不应被误判为公式。
相对路径 [脚本](<./$1.sh>) 与 [脚本二](<./$2.sh>) 同样互不干扰。
图片 ![公式 $x+1$](<./fig/$1.png>) 中的公式与路径也不干扰。
价格 $100 与公式 $dp[i](j)$ 同行不互相干扰。
"""
    assert check_text(clean_doc) == []

    bad_doc = """参考 [a](https://example.com/$1) 和 [b](https://example.com/$2)。
点击 [公式 $ x + 1 $](https://example.com/$3) 查看详情。
"""
    issues = check_text(bad_doc)
    assert [(i.line, i.rule, i.snippet) for i in issues] == [
        (1, "link-angle-brackets", "(https://example.com/$1) → (<https://example.com/$1>)"),
        (1, "link-angle-brackets", "(https://example.com/$2) → (<https://example.com/$2>)"),
        (2, "math-delimiter-space", "$ x + 1 $ → $x + 1$"),
        (2, "link-angle-brackets", "(https://example.com/$3) → (<https://example.com/$3>)"),
    ]


def test_display_math_closing_at_line_end_and_same_line_prose() -> None:
    doc = """$$
dp_i = dp_{i-1} + dp_{i-2} $$
块后使用Python需要检查。

$$dp[i](j)$$ 同行使用Python也要检查。
$$a$$ 使用Python $$b$$ 同样检查。
后续行使用Python不应被吞掉。
"""
    issues = check_text(doc)
    assert [(i.line, i.rule) for i in issues] == [
        (3, "space-cjk-latin"),
        (3, "space-cjk-latin"),
        (5, "space-cjk-latin"),
        (5, "space-cjk-latin"),
        (6, "space-cjk-latin"),
        (7, "space-cjk-latin"),
        (7, "space-cjk-latin"),
    ]


def test_math_delimiter_space_and_currency_exemption() -> None:
    doc = "公式 $ x + 1 $ 有空格，但价格 $100 和 $200 不是公式，正确公式是 $x+1$。"
    issues = check_text(doc)
    assert len(issues) == 1
    assert issues[0].rule == "math-delimiter-space"


def test_proper_nouns_and_unidiomatic_abbr() -> None:
    doc = "我在 github 上用 typescript 和 Ts 以及 h5 写 markdown。"
    issues = check_text(doc)
    by_rule = [(i.rule, i.severity, i.snippet) for i in issues]
    assert ("proper-noun-case", "error", "github") in by_rule
    assert ("proper-noun-case", "error", "typescript") in by_rule
    assert ("proper-noun-case", "error", "markdown") in by_rule
    assert ("unidiomatic-abbr", "warning", "Ts") in by_rule
    assert ("unidiomatic-abbr", "warning", "h5") in by_rule


def test_proper_nouns_sentence_end_period_and_path_boundaries() -> None:
    bad_doc = "I use github. I also like python. Try node.js."
    issues = check_text(bad_doc)
    assert [(i.rule, i.snippet) for i in issues] == [
        ("proper-noun-case", "github"),
        ("proper-noun-case", "python"),
        ("proper-noun-case", "node.js"),
    ]

    clean_doc = (
        "Node.js works well. Visit github.com or open python.py, "
        "./github, github/repo, obj.python, and my-github."
    )
    assert check_text(clean_doc) == []


def test_unclosed_code_fence_and_table_column_mismatch() -> None:
    doc = """| A | B |
| --- | --- |
| 1 | 2 | 3 |

```python
print("oops")
"""
    issues = check_text(doc)
    rules = [i.rule for i in issues]
    assert "table-column-mismatch" in rules
    assert "unclosed-code-fence" in rules


def test_protected_regions_ignored() -> None:
    doc = """---
note: 使用Python“引号”
---

行内代码 `使用Python和“引号”和[a](b)` 不报。
裸链接 https://github.com/user/repo 不报。
HTML 标签 <span class="github">内容</span> 中标签属性不报。
"""
    assert check_text(doc) == []


def test_cli_exit_codes_and_json_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ok_file = tmp_path / "ok.md"
    ok_file.write_text("使用 Python 的 `github` 和 h5。\n", encoding="utf-8")

    bad_file = tmp_path / "bad.md"
    bad_file.write_text("使用Python。\n", encoding="utf-8")

    # Only warning -> exit code 0
    assert main([str(ok_file), "--json"]) == 0
    # Error -> exit code 1
    assert main([str(bad_file)]) == 1
    # Missing file -> exit code 2
    assert main([str(tmp_path / "missing.md")]) == 2

    # Verify JSON payload structure on bad_file
    capsys.readouterr()
    assert main([str(bad_file), "--json"]) == 1
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["errors"] == 1
    assert payload["issues"][0]["rule"] == "space-cjk-latin"

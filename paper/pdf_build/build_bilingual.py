import re, sys
P = "/home/mina/Project/CT_US/CT_US_Paired_Registration/paper/"
en = open(P + "rebuild_report_explained.md", encoding="utf-8").read()
fa = open(P + "rebuild_report_explained_fa.md", encoding="utf-8").read()
header, body = en.split("## Contents", 1)
body = body[body.index("\n## 1."):]
LIST = re.compile(r"^\s*([-*] |\d+\. )")
def blank_before_lists(text):
    out, prev, fence = [], "", False
    for line in text.splitlines():
        if line.startswith("```"): fence = not fence
        if not fence and LIST.match(line) and prev.strip() and not LIST.match(prev) and not prev.startswith((" ", "|")):
            out.append("")
        out.append(line); prev = line
    return "\n".join(out)
def sections(text):
    text = blank_before_lists(text)
    parts = re.split(r"(?m)^(?=## )", text)
    return [re.sub(r"(?m)^---\s*$", "", p).strip() for p in parts if p.strip().startswith("## ")]
E, F = sections(body), sections(fa)
assert len(E) == len(F) == 14, (len(E), len(F))
head_lines = [l for l in header.splitlines() if l.strip() and not l.startswith("# ")]
toc_en = "\n".join(f"{i+1}. {e.splitlines()[0][3:].split('. ',1)[1]}" for i, e in enumerate(E))
toc_fa = "\n".join(f"{i+1}. {f.splitlines()[0][3:].split('. ',1)[1]}" for i, f in enumerate(F))
out = ['::: cover', '# Learning to register kidney ultrasound to CT: the complete explained report', '',
       '::: fatitle', 'ثبت تصویر سونوگرافی کلیه روی سی‌تی با یادگیری عمیق: گزارش کامل و توضیح‌داده‌شده', ':::', '',
       "\n".join(head_lines), '', ':::', '',
       '::: en', '[ENGLISH]{.lang}', '',
       '**How to read this document.** Every section is written twice: first in English (blue line on the left), then the same section in Persian (orange line on the right). The figures and the command list appear only in the English part; the Persian part names each figure and explains it. Numbers use ordinary digits (0–9) in both languages so they match the figures and tables. Section 6.5 explains what "25° and 25 mm" means.', '',
       '**Contents**', '', toc_en, ':::', '',
       '::: {.fa lang="fa" dir="rtl"}', '[فارسی]{.lang}', '',
       '**چطور این متن را بخوانیم.** هر بخش دو بار نوشته شده: اول به انگلیسی (خط آبی سمت چپ)، بعد همان بخش به فارسی (خط نارنجی سمت راست). شکل‌ها و فهرست دستورها فقط در بخش انگلیسی آمده‌اند؛ بخش فارسی نام هر شکل را می‌آورد و توضیحش می‌دهد. عددها در هر دو زبان با رقم معمولی (0 تا 9) نوشته شده‌اند تا با شکل‌ها و جدول‌ها یکی باشند. بخش ۶.۵ توضیح می‌دهد «25 درجه و 25 میلی‌متر» یعنی چه.', '',
       '**فهرست**', '', toc_fa, ':::', '']
for e, f in zip(E, F):
    out += ['::: en', '[ENGLISH]{.lang}', '', e, ':::', '',
            '::: {.fa lang="fa" dir="rtl"}', '[فارسی]{.lang}', '', f, ':::', '']
open(sys.argv[1], "w", encoding="utf-8").write("\n".join(out))
print(len(E), "sections")

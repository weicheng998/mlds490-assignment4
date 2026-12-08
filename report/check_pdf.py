"""Format check of the compiled report; exits non-zero if any rule is broken.
Rules (handout + my instructions): <= 10 pages; every page US Letter (612 x 792 pt); body text 12 pt;
1-inch margins: no text and no image outside the box x in [72, 540], y in [72, 720] (pt from the top-left),
except the page number alone in the bottom margin.
"""
import sys
from collections import Counter

import pdfplumber

path = sys.argv[1] if len(sys.argv) > 1 else "report/report.pdf"
TOL = 0.6
errors = []
with pdfplumber.open(path) as pdf:
    n = len(pdf.pages)
    if n > 10:
        errors.append(f"{n} pages > 10")
    sizes = Counter()
    for i, p in enumerate(pdf.pages, 1):
        if abs(p.width - 612) > 0.5 or abs(p.height - 792) > 0.5:
            errors.append(f"page {i}: size {p.width} x {p.height}, not US Letter")
        for c in p.chars:
            sizes[round(c["size"], 1)] += 1
            inside = (c["x0"] >= 72 - TOL and c["x1"] <= 540 + TOL and c["top"] >= 72 - TOL and c["bottom"] <= 720 + TOL)
            if not inside:
                is_pageno = c["text"].isdigit() and c["top"] > 720 and 250 < c["x0"] < 362
                if not is_pageno:
                    errors.append(f"page {i}: char {c['text']!r} at x={c['x0']:.1f}-{c['x1']:.1f}, "
                                  f"y={c['top']:.1f}-{c['bottom']:.1f} outside the 1-inch margins")
        for im in p.images:
            if im["x0"] < 72 - TOL or im["x1"] > 540 + TOL or im["top"] < 72 - TOL or im["bottom"] > 720 + TOL:
                errors.append(f"page {i}: image at x={im['x0']:.1f}-{im['x1']:.1f}, y={im['top']:.1f}-{im['bottom']:.1f} "
                              f"outside the margins")
    total = sum(sizes.values())
    body = sum(v for s, v in sizes.items() if 11.8 <= s <= 12.2)
    small = sum(v for s, v in sizes.items() if s < 9.5)
    mode = sizes.most_common(1)[0][0]
    print(f"pages: {n}; size: {pdf.pages[0].width} x {pdf.pages[0].height} pt; most common font size: {mode} pt; "
          f"12 pt share: {body / total:.1%}; chars < 9.5 pt: {small}")
    print("font sizes (pt: chars):", dict(sorted(sizes.items())))
    if not 11.8 <= mode <= 12.2:
        errors.append(f"body font size {mode} pt, not 12 pt")
    if small > 0.005 * total:  # sub/superscripts in math are smaller; anything more means small body text
        errors.append(f"{small} characters smaller than 9.5 pt (> 0.5% of all text)")
if errors:
    print("FORMAT CHECK FAILED:")
    for e in errors[:30]:
        print("  ", e)
    sys.exit(1)
print("FORMAT CHECK PASSED: <= 10 pages, US Letter, 12 pt body, 1-inch margins")

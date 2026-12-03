import json
import re
import html
import hashlib
from pathlib import Path
from bs4 import BeautifulSoup


ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "data" / "raw" / "who_articles.jsonl"

OUTPUT_FILE = (
    ROOT / "data" / "processed" / "articles_clean.jsonl"
)


# Arabic normalization for retrieval experiments
DIACRITICS = re.compile(
    r"[\u064B-\u065F\u0670]"
)

REFERENCE_HEADINGS = re.compile(
    r"(?m)^\s*(?:المراجع|المرجع|المرجعان|المصادر|المراجع العلمية|References)\s*:?\s*$"
)
NUMBERED = re.compile(r"^\s*\(?(\d{1,3})[.)]?\s+\S")


def _latin_ratio(line):
    letters = [c for c in line if c.isalpha()]
    return sum("a" <= c.lower() <= "z" for c in letters) / len(letters) if letters else 0.0


def separate_references(text):
    match = REFERENCE_HEADINGS.search(text)
    if match:
        return text[:match.start()].strip(), text[match.end():].strip()

    lines = text.splitlines()
    for i in range(len(lines) // 3, len(lines)):
        m = NUMBERED.match(lines[i])
        if m and m.group(1) == "1":
            nxt = NUMBERED.match(lines[i + 1]) if i + 1 < len(lines) else None
            if (nxt and nxt.group(1) == "2") or i >= len(lines) - 3:
                return "\n".join(lines[:i]).strip(), "\n".join(lines[i:]).strip()

    cut = len(lines)
    while cut > 0 and (_latin_ratio(lines[cut - 1]) > 0.5 or lines[cut - 1].startswith("http")):
        cut -= 1
    if cut < len(lines):
        return "\n".join(lines[:cut]).strip(), "\n".join(lines[cut:]).strip()
    return text, ""

HEADING_PATTERNS = re.compile(
    r"(?m)^\s*(?:لمحة عامة|مقدمة|الأعراض|الأسباب|"
    r"عوامل الخطر|التشخيص|العلاج|الوقاية|"
    r"المضاعفات|الانتشار|الاستجابة)\s*$"
)


def remove_html(text):

    text = html.unescape(text)

    return BeautifulSoup(
        text,
        "html.parser"
    ).get_text("\n")


def normalize_arabic(text):

    text = DIACRITICS.sub("", text)

    text = text.replace("ـ", "")

    # Normalize Alef variants
    text = re.sub(
        r"[أإآٱ]",
        "ا",
        text
    )

    # Normalize Persian characters only
    text = text.replace("ی", "ي")
    text = text.replace("ک", "ك")

    # Intentionally preserve:
    # ي, ى, ة, ه, ؤ, ئ

    return text


def clean_whitespace(text):

    lines = []

    for line in text.splitlines():

        line = re.sub(
            r"[ \t]+",
            " ",
            line
        ).strip()

        if not line:
            continue

        lines.append(line)

    return "\n".join(lines)


def remove_duplicate_lines(text):

    lines = text.splitlines()

    seen = set()
    result = []

    for line in lines:

        normalized = line.strip()

        if not normalized:
            continue

        # Preserve repeated short headings/bullets.
        # Remove exact duplicate long paragraphs.
        if len(normalized) > 100:

            if normalized in seen:
                continue

            seen.add(normalized)

        result.append(line)

    return "\n".join(result)




def main():

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    articles = []

    seen_urls = set()
    seen_content = set()

    with open(
        INPUT_FILE,
        encoding="utf-8"
    ) as file:

        for line in file:

            if not line.strip():
                continue

            article = json.loads(line)

            url = article["source_url"]

            if url in seen_urls:
                continue

            seen_urls.add(url)

            original = article["text"]

            # 1. HTML cleanup
            text = remove_html(original)

            # 2. Remove duplicated paragraphs
            text = remove_duplicate_lines(text)

            # 3. Normalize whitespace
            text = clean_whitespace(text)

            # 4. Separate references
            body, references = separate_references(text)

            # 5. Create retrieval-normalized copy
            normalized = normalize_arabic(body)

            # 6. Detect duplicate content
            fingerprint = hashlib.sha256(
                normalized.encode("utf-8")
            ).hexdigest()

            if fingerprint in seen_content:
                print("Duplicate content:", article["title"])
                continue

            seen_content.add(fingerprint)

            if len(body) < 500:
                print("Too short:", article["title"])
                continue
            # Generate article ID if missing
            if not article.get("article_id"):

                article["article_id"] = hashlib.sha256(
                    article["source_url"].encode("utf-8")
                ).hexdigest()[:16]

            article["original_text"] = original
            article["cleaned_text"] = body
            article["normalized_text"] = normalized
            article["references_text"] = references

            article["content_hash"] = fingerprint

            article["cleaning_info"] = {
                "diacritics_removed": True,
                "tatweel_removed": True,
                "alef_normalized": True,
                "ya_maqsura_preserved": True,
                "ta_marbuta_preserved": True
            }

            articles.append(article)

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        for article in articles:

            file.write(
                json.dumps(
                    article,
                    ensure_ascii=False
                ) + "\n"
            )

    print("\n========== CLEANING REPORT ==========")
    print("Unique articles:", len(articles))
    print("With references split:", sum(bool(a["references_text"]) for a in articles))
    print("Output:", OUTPUT_FILE)


if __name__ == "__main__":
    main()

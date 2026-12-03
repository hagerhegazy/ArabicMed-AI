import json
import re
import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "data" / "processed" / "articles_clean.jsonl"
OUTPUT_FILE = ROOT / "data" / "processed" / "chunks.jsonl"

CHUNK_SIZE = 1200
OVERLAP_SENTENCES = 2
MIN_CHUNK_SIZE = 100


KNOWN_HEADINGS = {
    "لمحة عامة",
    "مقدمة",
    "الأسباب",
    "أسباب المرض",
    "أسباب زيادة الوزن والسمنة",
    "الأعراض",
    "العلامات والأعراض",
    "عوامل الخطر",
    "التشخيص",
    "العلاج",
    "الوقاية",
    "المضاعفات",
    "الانتشار",
    "الاستجابة",
    "من هم المعرضون لخطر المرض؟",
    "كيف يمكن الوقاية من المرض؟",
    "نظرة عامة", "حقائق رئيسية", "الحقائق الرئيسية", "حقائق أساسية", "استجابة المنظمة", "استجابة منظمة الصحة العالمية", "نطاق المشكلة"
}


DIACRITICS = re.compile(r"[\u064B-\u065F\u0670\u0640]")
KNOWN_NORM = {DIACRITICS.sub("", h) for h in KNOWN_HEADINGS}


def is_heading_line(line):
    raw = line.strip()
    n = DIACRITICS.sub("", raw).rstrip(":").strip()
    if n in KNOWN_NORM:
        return True
    return (
        2 <= len(n) <= 45
        and not raw.endswith(":")
        and not raw.startswith("|")
        and not n.startswith(("-", "•", "(", "["))
        and not re.match(r"^\d", n)
        and not n.endswith((".", "،", "؛", ","))
        and not re.search(r"[A-Za-z]", n)
    )


def split_sections(text):
    sections = []
    current_heading = "محتوى عام"
    current_lines = []

    for line in text.splitlines():
        line = line.strip()

        if not line:
            continue

        if is_heading_line(line):
            if current_lines:
                sections.append({
                    "heading": current_heading,
                    "text": "\n".join(current_lines)
                })

            current_heading = line
            current_lines = []

        else:
            current_lines.append(line)

    if current_lines:
        sections.append({
            "heading": current_heading,
            "text": "\n".join(current_lines)
        })

    return sections


def split_sentences(text):

    sentences = re.split(
        r'(?<=[.!؟?؛])\s+|\n+',
        text
    )

    return [
        s.strip()
        for s in sentences
        if s.strip()
    ]


def split_long_sentence(sentence):

    words = sentence.split()

    parts = []
    current = []

    for word in words:

        candidate = " ".join(current + [word])

        if len(candidate) > CHUNK_SIZE and current:

            parts.append(" ".join(current))
            current = [word]

        else:
            current.append(word)

    if current:
        parts.append(" ".join(current))

    return parts


def create_chunks(text):

    sections = split_sections(text)

    chunks = []

    for section in sections:

        heading = section["heading"]

        sentences = split_sentences(
            section["text"]
        )

        expanded = []

        for sentence in sentences:

            if len(sentence) > CHUNK_SIZE:
                expanded.extend(
                    split_long_sentence(sentence)
                )
            else:
                expanded.append(sentence)

        current = []
        current_length = 0

        for sentence in expanded:

            candidate_length = (
                current_length
                + len(sentence)
                + (1 if current else 0)
            )

            if candidate_length > CHUNK_SIZE and current:

                chunks.append({
                    "section": heading,
                    "text": " ".join(current)
                })

                # Carry over the previous two sentences
                current = current[-OVERLAP_SENTENCES:]

                current_length = len(
                    " ".join(current)
                )

            current.append(sentence)

            current_length = len(
                " ".join(current)
            )

        if current:

            chunks.append({
                "section": heading,
                "text": " ".join(current)
            })

    # Merge very small chunks with their previous
    # chunk from the same article section when possible
    merged = []

    for chunk in chunks:

        if (
            merged
            and len(chunk["text"]) < MIN_CHUNK_SIZE
            and merged[-1]["section"] == chunk["section"]
        ):

            merged[-1]["text"] += " " + chunk["text"]

        else:
            merged.append(chunk)

    return merged


def main():

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    all_chunks = []

    with open(
        INPUT_FILE,
        encoding="utf-8"
    ) as file:

        for line in file:

            if not line.strip():
                continue

            article = json.loads(line)

            article_chunks = create_chunks(
                article["cleaned_text"]
            )

            for index, item in enumerate(article_chunks):

                text = item["text"]

                article_id = article.get("article_id")

                if not article_id:

                    article_id = hashlib.sha256(
                        article["source_url"].encode("utf-8")
                    ).hexdigest()[:16]

                chunk_id = hashlib.sha256(
                    f"{article_id}_{index}".encode()
                ).hexdigest()[:20]

                all_chunks.append({

                    "chunk_id": chunk_id,

                    "article_id": article_id,

                    "chunk_index": index,

                    "title": article["title"],

                    "section": item["section"],

                    "text": text,

                    "source": article["source"],

                    "source_url": article["source_url"],

                    "language": article["language"],

                    "license": article["license"],

                    "license_verified": article.get(
                        "license_verified",
                        False
                    )

                })

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        for chunk in all_chunks:

            file.write(
                json.dumps(
                    chunk,
                    ensure_ascii=False
                ) + "\n"
            )

    lengths = [
        len(chunk["text"])
        for chunk in all_chunks
    ]

    print("\n========== CHUNKING REPORT ==========")

    print("Total chunks:", len(all_chunks))

    if lengths:

        print("Minimum length:", min(lengths))
        print("Maximum length:", max(lengths))
        print(
            "Average length:",
            round(sum(lengths) / len(lengths), 2)
        )

    print("Output:", OUTPUT_FILE)


if __name__ == "__main__":
    main()

import json
import time
import hashlib
from pathlib import Path
from datetime import datetime, timezone
from urllib.parse import urljoin, urlparse

import requests
import trafilatura
from bs4 import BeautifulSoup


ROOT = Path(__file__).resolve().parents[2]

OUTPUT_FILE = ROOT / "data" / "raw" / "who_articles.jsonl"
FAILED_FILE = ROOT / "data" / "raw" / "failed_urls.json"

INDEX_URL = "https://www.who.int/ar/news-room/fact-sheets"

TARGET_ARTICLES = 100

DETAIL_PREFIX = (
    "https://www.who.int/ar/news-room/fact-sheets/detail/"
)

HEADERS = {
    "User-Agent": "ArabicMedAI-Research/1.0 (educational project)"
}

session = requests.Session()
session.headers.update(HEADERS)


def get_article_urls():

    response = session.get(
        INDEX_URL,
        timeout=30
    )

    response.raise_for_status()

    soup = BeautifulSoup(
        response.text,
        "html.parser"
    )

    urls = set()

    for link in soup.find_all("a", href=True):

        url = urljoin(
            INDEX_URL,
            link["href"]
        )

        parsed = urlparse(url)

        # Accept only WHO Arabic fact-sheet detail pages
        if (
            parsed.netloc == "www.who.int"
            and parsed.path.startswith(
                "/ar/news-room/fact-sheets/detail/"
            )
        ):

            clean_url = (
                parsed.scheme + "://" +
                parsed.netloc + parsed.path
            )

            urls.add(clean_url)

    return sorted(urls)


def scrape_article(url):

    response = session.get(
        url,
        timeout=30
    )

    response.raise_for_status()

    html = response.text

    soup = BeautifulSoup(
        html,
        "html.parser"
    )

    title_tag = soup.find("h1")

    if not title_tag:
        raise ValueError("Article title not found")

    title = title_tag.get_text(
        " ",
        strip=True
    )

    text = trafilatura.extract(
        html,
        url=url,
        include_comments=False,
        include_tables=True,
        favor_precision=True
    )

    if not text or len(text) < 500:
        raise ValueError("Insufficient article content")

    article_id = hashlib.sha256(
        url.encode("utf-8")
    ).hexdigest()[:16]

    # Extract publication date when available
    date_tag = soup.find(
        "meta",
        property="article:published_time"
    )

    published_at = (
        date_tag.get("content")
        if date_tag
        else None
    )

    return {
        "article_id": article_id,
        "title": title,
        "text": text,
        "source": "World Health Organization",
        "source_url": url,
        "language": "ar",
        "published_at": published_at,
        "accessed_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "license": "Requires individual verification",
        "license_verified": False
    }


def load_existing_articles():

    existing = {}

    if not OUTPUT_FILE.exists():
        return existing

    with open(
        OUTPUT_FILE,
        encoding="utf-8"
    ) as file:

        for line in file:

            if not line.strip():
                continue

            article = json.loads(line)

            existing[article["source_url"]] = article

    return existing


def main():

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    print("Discovering WHO Arabic articles...")

    urls = get_article_urls()

    print(f"Discovered URLs: {len(urls)}")

    existing = load_existing_articles()

    print(f"Already collected: {len(existing)}")

    failed = []

    for url in urls:

        if len(existing) >= TARGET_ARTICLES:
            break

        if url in existing:
            continue

        try:

            article = scrape_article(url)

            existing[url] = article

            print(
                f"[{len(existing)}/{TARGET_ARTICLES}] "
                f"Success: {article['title']}"
            )

        except Exception as error:

            failed.append({
                "url": url,
                "error": str(error)
            })

            print(f"Failed: {url}")
            print(error)

        time.sleep(1.5)

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        for article in existing.values():

            file.write(
                json.dumps(
                    article,
                    ensure_ascii=False
                ) + "\n"
            )

    with open(
        FAILED_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            failed,
            file,
            ensure_ascii=False,
            indent=2
        )

    print("\n========== FINAL REPORT ==========")
    print("Discovered:", len(urls))
    print("Collected:", len(existing))
    print("Failed:", len(failed))

    if len(existing) < TARGET_ARTICLES:

        print(
            "WARNING: Fewer than 100 articles collected. "
            "Check the index and retry."
        )


if __name__ == "__main__":
    main()

"""
Stiahne legitímne URL zo Tranco Top 1M domén
scrapovaním interných odkazov z HTML.

Spustenie:
    pip install requests beautifulsoup4 tqdm
    python collect_legit.py

Výstup:
    legit_urls.txt
"""

import csv
import io
import random
import signal
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup
from tqdm import tqdm

TRANCO_URL      = "https://tranco-list.eu/top-1m.csv.zip"
OUTPUT          = "legit_urls.txt"
TARGET_URLS     = 60_000
DOMAINS_TO_TRY  = 5_000
LINKS_PER_SITE  = 25
WORKERS         = 30
REQUEST_TIMEOUT = 4

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
}

# Globálny zoznam — uložíme aj pri Ctrl+C
all_urls = []
seen_urls = set()


def save(path=OUTPUT):
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(all_urls))
    print(f"\nUložených {len(all_urls)} URL do {path}")


def handle_interrupt(sig, frame):
    print("\nPrerušené — ukladám čo mám...")
    save()
    sys.exit(0)


signal.signal(signal.SIGINT, handle_interrupt)


def fetch_tranco_domains(limit: int) -> list:
    print("Sťahujem Tranco Top 1M...")
    r = requests.get(TRANCO_URL, timeout=60, stream=True)
    r.raise_for_status()
    content = b""
    for chunk in r.iter_content(65536):
        content += chunk
    z = zipfile.ZipFile(io.BytesIO(content))
    domains = []
    with z.open(z.namelist()[0]) as f:
        reader = csv.reader(io.TextIOWrapper(f))
        for row in reader:
            if len(row) >= 2:
                domains.append(row[1].strip())
            if len(domains) >= limit:
                break
    print(f"Stiahnutých domén: {len(domains)}")
    return domains


def is_internal(base_domain: str, url: str) -> bool:
    try:
        host = urlparse(url).netloc.lower().lstrip("www.")
        base = base_domain.lower().lstrip("www.")
        return host == base or host.endswith("." + base)
    except Exception:
        return False


def scrape_domain(domain: str) -> list:
    collected = []
    for scheme in ("https", "http"):
        try:
            r = requests.get(
                f"{scheme}://{domain}",
                headers=HEADERS,
                timeout=REQUEST_TIMEOUT,
                allow_redirects=True,
            )
            if r.status_code != 200:
                continue
            if "text/html" not in r.headers.get("Content-Type", ""):
                continue

            soup = BeautifulSoup(r.content, "html.parser")
            seen = set()

            if r.url not in seen:
                seen.add(r.url)
                collected.append(r.url)

            for tag in soup.find_all("a", href=True):
                href = tag["href"].strip()
                if not href or href.startswith(("#", "mailto:", "tel:", "javascript:")):
                    continue
                full = urljoin(r.url, href).split("#")[0]
                if not full.startswith(("http://", "https://")):
                    continue
                if not is_internal(domain, full):
                    continue
                if urlparse(full).path in ("", "/"):
                    continue
                if full not in seen:
                    seen.add(full)
                    collected.append(full)
                if len(collected) >= LINKS_PER_SITE:
                    break
            break
        except Exception:
            continue
    return collected


def main():
    global all_urls, seen_urls

    domains = fetch_tranco_domains(DOMAINS_TO_TRY)
    random.seed(42)
    random.shuffle(domains)

    print(f"Scrapujem ({WORKERS} vlákien, cieľ: {TARGET_URLS} URL)...")
    print("Ctrl+C kedykoľvek — URL sa uložia automaticky\n")

    stop = False

    with ThreadPoolExecutor(max_workers=WORKERS) as executor:
        futures = {executor.submit(scrape_domain, d): d for d in domains}

        with tqdm(total=len(domains), unit="domain") as bar:
            for future in as_completed(futures):
                if stop:
                    future.cancel()
                    continue

                bar.update(1)
                for url in future.result():
                    if url not in seen_urls:
                        seen_urls.add(url)
                        all_urls.append(url)

                bar.set_postfix(urls=len(all_urls))

                # Priebežné ukladanie každých 5000 URL
                if len(all_urls) % 5000 < LINKS_PER_SITE and len(all_urls) >= 5000:
                    save()

                if len(all_urls) >= TARGET_URLS:
                    stop = True

    save()

    lengths = sorted(len(u) for u in all_urls)
    if lengths:
        n = len(lengths)
        print(f"Dĺžka URL — median: {lengths[n//2]}, "
              f"p10: {lengths[n//10]}, p90: {lengths[9*n//10]}, "
              f"max: {lengths[-1]}")


if __name__ == "__main__":
    main()
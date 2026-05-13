"""
Načíta phishingové URL z lokálneho PhishTank CSV súboru.

Spustenie:
    python collect_phishing.py

Vstup:  verified_online.csv  (stiahnutý z phishtank.com)
Výstup: phishing_urls.txt    — jeden URL na riadok
"""

import csv

INPUT  = "verified_online.csv"
OUTPUT = "phishing_urls.txt"
LIMIT  = 50_000


def main():
    urls = []

    with open(INPUT, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            url = row.get("url", "").strip()
            if url.startswith("http"):
                urls.append(url)
            if len(urls) >= LIMIT:
                break

    print(f"Načítaných: {len(urls)} phishing URL")

    with open(OUTPUT, "w", encoding='utf-8') as f:
        f.write("\n".join(urls))

    print(f"Uložené do: {OUTPUT}")


if __name__ == "__main__":
    main()
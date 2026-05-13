"""
Zostaví dataset 1:1 (40 000 phishing + 40 000 legit = 80 000)
a extrahuje features podľa BP.

Spustenie:
    pip install requests dnspython tqdm pandas
    python build_dataset.py
"""

import csv
import requests
import ipaddress
import random
import re
import signal
import socket
import ssl
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import urlparse

import pandas as pd
from tqdm import tqdm

PHISHING_CSV = "verified_online.csv"
LEGIT_TXT    = "legit_urls.txt"
OUTPUT       = "dataset_balanced-v3.csv"
N_PHISHING   = 40_000
N_LEGIT      = 40_000
WORKERS      = 100        # paralelné vlákna — zvýš na 80-100 ak CPU dovolí
DNS_TIMEOUT  = 2
TLS_TIMEOUT  = 2

BRAND_KEYWORDS = {
    "paypal","apple","google","microsoft","amazon","facebook","instagram",
    "twitter","netflix","ebay","wellsfargo","bankofamerica","chase",
    "dhl","fedex","ups","linkedin","dropbox","adobe","steam","binance",
}
SUSPICIOUS_KEYWORDS = {
    "login","signin","sign-in","secure","verify","verification","update",
    "confirm","account","banking","password","credential","support",
    "helpdesk","alert","suspended","unlock","recover","validate",
}
URL_SHORTENERS = {
    "bit.ly","tinyurl.com","goo.gl","t.co","ow.ly","is.gd",
    "buff.ly","adf.ly","bit.do","short.link","tiny.cc","rb.gy",
}

# Limit concurrent WHOIS calls — WHOIS servers block on too many simultaneous TCP connections
_whois_sem = threading.Semaphore(3)

# Globálne — uložíme aj pri Ctrl+C
records = []

def save():
    if records:
        pd.DataFrame(records).to_csv(OUTPUT, index=False)
        print(f"\nUložených {len(records)} riadkov do {OUTPUT}")

def handle_interrupt(sig, frame):
    print("\nPrerušené — ukladám...")
    save()
    sys.exit(0)

signal.signal(signal.SIGINT, handle_interrupt)


# ── Načítanie URL ─────────────────────────────────────────────

def load_phishing(path, limit):
    urls = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            u = row.get("url", "").strip()
            if u.startswith("http"):
                urls.append(u)
            if len(urls) >= limit:
                break
    print(f"Phishing: {len(urls)}")
    return urls

def load_legit(path, limit):
    with open(path, encoding="utf-8") as f:
        urls = [u.strip() for u in f if u.strip().startswith("http")]
    urls = list(dict.fromkeys(urls))
    random.shuffle(urls)
    print(f"Legit: {len(urls[:limit])}")
    return urls[:limit]


# ── Pomocné ───────────────────────────────────────────────────

def count_digits(s):   return sum(1 for c in s if c.isdigit())
def count_vowels(s):   return sum(1 for c in s.lower() if c in "aeiou")
def is_ip(host):
    try: ipaddress.ip_address(host); return 1
    except ValueError: return 0

def count_subdomains(host):
    host = re.sub(r"^www\.", "", host)
    return max(0, len(host.split(".")) - 2)

def check_tls(host):
    try:
        ctx = ssl.create_default_context()
        with ctx.wrap_socket(socket.socket(), server_hostname=host) as s:
            s.settimeout(TLS_TIMEOUT)
            s.connect((host, 443))
            return 1 if s.getpeercert() else 0
    except Exception:
        return 0

def dns_features(host):
    out = {"dns_a_count":0,"dns_ns_count":0,"dns_mx_count":0,
           "dns_ttl":0,"dns_has_spf":0}
    try:
        import dns.resolver
        try:
            a = dns.resolver.resolve(host, "A", lifetime=DNS_TIMEOUT)
            out["dns_a_count"] = len(list(a))
            out["dns_ttl"]     = a.rrset.ttl
        except Exception: pass
        try:
            out["dns_ns_count"] = len(list(dns.resolver.resolve(host,"NS",lifetime=DNS_TIMEOUT)))
        except Exception: pass
        try:
            out["dns_mx_count"] = len(list(dns.resolver.resolve(host,"MX",lifetime=DNS_TIMEOUT)))
        except Exception: pass
        try:
            txt = dns.resolver.resolve(host,"TXT",lifetime=DNS_TIMEOUT)
            out["dns_has_spf"] = int(any("spf1" in str(r).lower() for r in txt))
        except Exception: pass
    except ImportError: pass
    return out


# ── Feature extraction ────────────────────────────────────────

def extract(item: dict) -> dict | None:
    url   = item["url"]
    label = item["label"]
    try:
        parsed    = urlparse(url)
        host      = parsed.netloc.split(":")[0].lower()
        path      = parsed.path or ""
        query     = parsed.query or ""
        directory = path.rsplit("/", 1)[0] if "/" in path else ""
        filename  = path.rsplit("/", 1)[1] if "/" in path else path

        f = {}

        # 1. LEXIKÁLNE
        f["len_url"]       = len(url)
        f["len_domain"]    = len(host)
        f["len_directory"] = len(directory)
        f["len_filename"]  = len(filename)
        f["len_params"]    = len(query)

        for ch, name in [
            (".","dot"),("-","hyphen"),("_","underscore"),("/","slash"),
            ("?","question"),("=","equal"),("@","at"),("&","ampersand"),
            ("#","hash"),("%","percent"),("$","dollar"),
        ]:
            f[f"url_{name}"] = url.count(ch)

        for ch, name in [(".","dot"),("-","hyphen"),("_","underscore"),("@","at")]:
            f[f"domain_{name}"] = host.count(ch)

        for ch, name in [(".","dot"),("-","hyphen"),("/","slash"),("_","underscore")]:
            f[f"dir_{name}"] = directory.count(ch)

        for ch, name in [(".","dot"),("=","equal"),("&","ampersand"),("%","percent")]:
            f[f"params_{name}"] = query.count(ch)

        f["url_digits"]    = count_digits(url)
        f["domain_digits"] = count_digits(host)
        f["domain_vowels"] = count_vowels(host)
        f["domain_is_ip"]  = is_ip(host)

        # 2. ŠTRUKTÚRNE
        f["num_subdomains"]          = count_subdomains(host)
        f["is_https"]                = int(parsed.scheme == "https")
        f["has_port"]                = int(":" in parsed.netloc)
        f["path_url_ratio"]          = round(len(path) / max(len(url), 1), 4)
        f["is_shortened"]            = int(host.lstrip("www.") in URL_SHORTENERS)
        f["has_email"]               = int(bool(re.search(
            r"[a-z0-9._%+\-]+@[a-z0-9.\-]+\.[a-z]{2,}", url, re.I)))
        f["has_brand_keyword"]       = int(any(b in url.lower() for b in BRAND_KEYWORDS))
        f["has_suspicious_keyword"]  = int(any(k in url.lower() for k in SUSPICIOUS_KEYWORDS))

        # 3. DNS
        f.update(dns_features(host))
        try:
            import whois as _whois
            from datetime import datetime, timezone
            now = datetime.now(timezone.utc)
            with _whois_sem:
                w = _whois.whois(host)
            if w and w.creation_date:
                cd = w.creation_date
                if isinstance(cd, list):
                    cd = cd[0]
                if cd.tzinfo is None:
                    cd = cd.replace(tzinfo=timezone.utc)
                f['domain_age_days'] = max(0, (now - cd).days)
            else:
                f['domain_age_days'] = -1
            if w and w.expiration_date:
                ed = w.expiration_date
                if isinstance(ed, list):
                    ed = ed[0]
                if ed.tzinfo is None:
                    ed = ed.replace(tzinfo=timezone.utc)
                f['domain_expiry_days'] = max(0, (ed - now).days)
            else:
                f['domain_expiry_days'] = -1
        except Exception:
            f['domain_age_days'] = -1
            f['domain_expiry_days'] = -1

        # 4. BEZPEČNOSTNÉ
        f["tls_valid"]     = check_tls(host)
        try:
            resp = requests.get(
                url,
                headers={'User-Agent': 'Mozilla/5.0'},
                timeout=3,
                allow_redirects=True,
                verify=False,
            )
            f['num_redirects'] = len(resp.history)
        except Exception:
            f['num_redirects'] = 0       # pri HTTP requeste — doplníš neskôr

        f["url"]   = url
        f["label"] = label
        return f

    except Exception:
        return None


# ── Main ──────────────────────────────────────────────────────

def main():
    global records
    random.seed(42)

    phishing = load_phishing(PHISHING_CSV, N_PHISHING)
    legit    = load_legit(LEGIT_TXT, N_LEGIT)

    items = (
        [{"url": u, "label": 1} for u in phishing] +
        [{"url": u, "label": 0} for u in legit]
    )
    random.shuffle(items)

    print(f"\nExtrakcia features — {len(items)} URL, {WORKERS} vlákien")
    print("Ctrl+C kedykoľvek — uloží sa automaticky\n")

    errors = 0
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futures = {ex.submit(extract, item): item for item in items}
        with tqdm(total=len(items), unit="url") as bar:
            for future in as_completed(futures):
                bar.update(1)
                result = future.result()
                if result:
                    records.append(result)
                else:
                    errors += 1
                bar.set_postfix(ok=len(records), err=errors)

                if len(records) % 5000 == 0 and len(records) > 0:
                    pd.DataFrame(records).to_csv(OUTPUT, index=False)

    save()
    df = pd.DataFrame(records)
    print(f"\nPhishing : {(df.label==1).sum()}")
    print(f"Legit    : {(df.label==0).sum()}")
    print(f"Features : {len(df.columns)-2}")
    print(f"Chyby    : {errors}")


if __name__ == "__main__":
    main()
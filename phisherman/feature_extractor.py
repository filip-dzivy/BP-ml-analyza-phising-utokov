"""
Feature Extractor — produkuje presne 46 features
ktoré očakáva phishing_model_final.pkl
"""

import ipaddress
import re
import socket
import ssl
import time
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup
import warnings
warnings.filterwarnings('ignore')

BRAND_KEYWORDS = {
    'paypal','apple','google','microsoft','amazon','facebook','instagram',
    'twitter','netflix','ebay','wellsfargo','bankofamerica','chase',
    'dhl','fedex','ups','linkedin','dropbox','adobe','steam','binance',
}
SUSPICIOUS_KEYWORDS = {
    'login','signin','sign-in','secure','verify','verification','update',
    'confirm','account','banking','password','credential','support',
    'helpdesk','alert','suspended','unlock','recover','validate',
}
URL_SHORTENERS = {
    'bit.ly','tinyurl.com','goo.gl','t.co','ow.ly','is.gd',
    'buff.ly','adf.ly','bit.do','short.link','tiny.cc','rb.gy',
}


def _c(s, ch):
    return (s or '').count(ch)

def _digits(s):
    return sum(1 for c in (s or '') if c.isdigit())

def _vowels(s):
    return sum(1 for c in (s or '').lower() if c in 'aeiou')

def _is_ip(host):
    try:
        ipaddress.ip_address(host)
        return 1
    except ValueError:
        return 0

def _subdomains(host):
    host = re.sub(r'^www\.', '', host)
    return max(0, len(host.split('.')) - 2)

def _check_tls(host, timeout=2):
    try:
        ctx = ssl.create_default_context()
        with ctx.wrap_socket(socket.socket(), server_hostname=host) as s:
            s.settimeout(timeout)
            s.connect((host, 443))
            return 1 if s.getpeercert() else 0
    except Exception:
        return 0

def _dns_features(host, timeout=2):
    out = {
        'dns_a_count': 0,
        'dns_ns_count': 0,
        'dns_mx_count': 0,
        'dns_ttl': 0,
        'dns_has_spf': 0,
    }
    try:
        import dns.resolver
        try:
            a = dns.resolver.resolve(host, 'A', lifetime=timeout)
            out['dns_a_count'] = len(list(a))
            out['dns_ttl'] = a.rrset.ttl
        except Exception:
            pass
        try:
            out['dns_ns_count'] = len(list(dns.resolver.resolve(host, 'NS', lifetime=timeout)))
        except Exception:
            pass
        try:
            out['dns_mx_count'] = len(list(dns.resolver.resolve(host, 'MX', lifetime=timeout)))
        except Exception:
            pass
        try:
            txt = dns.resolver.resolve(host, 'TXT', lifetime=timeout)
            out['dns_has_spf'] = int(any('spf1' in str(r).lower() for r in txt))
        except Exception:
            pass
    except ImportError:
        pass
    return out


class FeatureExtractor:
    def __init__(self, timeout=5):
        self.timeout = timeout

    def extract_features(self, url):
        try:
            parsed    = urlparse(url if '://' in url else 'https://' + url)
            host      = parsed.netloc.split(':')[0].lower()
            path      = parsed.path or ''
            query     = parsed.query or ''
            directory = path.rsplit('/', 1)[0] if '/' in path else ''
            filename  = path.rsplit('/', 1)[1] if '/' in path else path

            f = {}

            # ── 1. Dĺžky ─────────────────────────────────────
            f['len_url']       = len(url)
            f['len_domain']    = len(host)
            f['len_directory'] = len(directory)
            f['len_filename']  = len(filename)
            f['len_params']    = len(query)

            # ── 2. Znaky v URL ────────────────────────────────
            f['url_dot']        = _c(url, '.')
            f['url_hyphen']     = _c(url, '-')
            f['url_underscore'] = _c(url, '_')
            f['url_slash']      = _c(url, '/')
            f['url_question']   = _c(url, '?')
            f['url_equal']      = _c(url, '=')
            f['url_at']         = _c(url, '@')
            f['url_ampersand']  = _c(url, '&')
            f['url_hash']       = _c(url, '#')
            f['url_percent']    = _c(url, '%')
            f['url_dollar']     = _c(url, '$')
            f['url_digits']     = _digits(url)

            # ── 3. Znaky v doméne ─────────────────────────────
            f['domain_dot']       = _c(host, '.')
            f['domain_hyphen']    = _c(host, '-')
            f['domain_underscore']= _c(host, '_')
            f['domain_at']        = _c(host, '@')
            f['domain_digits']    = _digits(host)
            f['domain_vowels']    = _vowels(host)
            f['domain_is_ip']     = _is_ip(host)

            # ── 4. Znaky v adresári ───────────────────────────
            f['dir_dot']       = _c(directory, '.')
            f['dir_hyphen']    = _c(directory, '-')
            f['dir_slash']     = _c(directory, '/')
            f['dir_underscore']= _c(directory, '_')

            # ── 5. Znaky v parametroch ────────────────────────
            f['params_dot']      = _c(query, '.')
            f['params_equal']    = _c(query, '=')
            f['params_ampersand']= _c(query, '&')
            f['params_percent']  = _c(query, '%')

            # ── 6. Štruktúrne ─────────────────────────────────
            f['num_subdomains']          = _subdomains(host)
            f['is_https']                = int(parsed.scheme == 'https')
            f['has_port']                = int(':' in parsed.netloc)
            f['path_url_ratio']          = round(len(path) / max(len(url), 1), 4)
            f['is_shortened']            = int(host.lstrip('www.') in URL_SHORTENERS)
            f['has_email']               = int(bool(re.search(
                r'[a-z0-9._%+\-]+@[a-z0-9.\-]+\.[a-z]{2,}', url, re.I)))
            f['has_brand_keyword']       = int(any(b in url.lower() for b in BRAND_KEYWORDS))
            f['has_suspicious_keyword']  = int(any(k in url.lower() for k in SUSPICIOUS_KEYWORDS))

            # ── 7. DNS ────────────────────────────────────────
            f.update(_dns_features(host, timeout=min(self.timeout, 2)))

            # ── 8. Bezpečnostné ───────────────────────────────
            f['tls_valid'] = _check_tls(host, timeout=2)

            return f

        except Exception:
            return self._default_features()

    def _default_features(self):
        return {
            'len_url':0,'len_domain':0,'len_directory':0,'len_filename':0,'len_params':0,
            'url_dot':0,'url_hyphen':0,'url_underscore':0,'url_slash':0,'url_question':0,
            'url_equal':0,'url_at':0,'url_ampersand':0,'url_hash':0,'url_percent':0,
            'url_dollar':0,'url_digits':0,
            'domain_dot':0,'domain_hyphen':0,'domain_underscore':0,'domain_at':0,
            'domain_digits':0,'domain_vowels':0,'domain_is_ip':0,
            'dir_dot':0,'dir_hyphen':0,'dir_slash':0,'dir_underscore':0,
            'params_dot':0,'params_equal':0,'params_ampersand':0,'params_percent':0,
            'num_subdomains':0,'is_https':0,'has_port':0,'path_url_ratio':0.0,
            'is_shortened':0,'has_email':0,'has_brand_keyword':0,'has_suspicious_keyword':0,
            'dns_a_count':0,'dns_ns_count':0,'dns_mx_count':0,'dns_ttl':0,'dns_has_spf':0,
            'tls_valid':0,
        }
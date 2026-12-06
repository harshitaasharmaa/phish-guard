"""URL validation and URL-only feature extraction for PhishGuard."""
import ipaddress
import re
import socket
from urllib.parse import urlparse

import requests

COMMON_SHORTENERS = {
    "bit.ly", "goo.gl", "shorte.st", "go2l.ink", "x.co", "ow.ly", "t.co",
    "tinyurl.com", "tr.im", "is.gd", "cli.gs", "yfrog.com", "migre.me",
    "ff.im", "tiny.cc", "url4.eu", "twit.ac", "su.pr", "twurl.nl",
    "snipurl.com", "short.to", "budurl.com", "ping.fm", "post.ly",
    "just.as", "bkite.com", "snipr.com", "fic.kr", "loopt.us", "doiop.com",
    "short.ie", "kl.am", "wp.me", "rubyurl.com", "om.ly", "to.ly",
    "bit.do", "t.ly", "lnkd.in", "db.tt", "qr.ae", "adf.ly", "bitly.com",
    "cur.lv", "ity.im", "q.gs", "linkrex.net"
}


def validate_url(url_string):
    """Return (valid, message, parsed_url); prepend http:// when scheme is omitted."""
    if not isinstance(url_string, str):
        return False, "Please enter a website address.", None

    value = url_string.strip()
    if not value:
        return False, "Please enter a website address.", None

    if any(character.isspace() for character in value):
        return False, "The URL cannot contain spaces.", None

    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", value):
        value = "http://" + value

    try:
        parsed = urlparse(value)
        if parsed.scheme.lower() not in ("http", "https"):
            return False, "Only HTTP and HTTPS website addresses are supported.", None

        host = parsed.hostname
        if not host:
            return False, "Enter a valid domain name or IP address.", None

        # Accessing .port validates malformed and out-of-range ports.
        _ = parsed.port

        try:
            ipaddress.ip_address(host)
            return True, "", parsed
        except ValueError:
            pass

        try:
            ascii_host = host.encode("idna").decode("ascii")
        except UnicodeError:
            return False, "The domain name format is invalid.", None

        if len(ascii_host) > 253:
            return False, "The domain name is too long.", None

        normalized = ascii_host.rstrip(".")
        labels = normalized.split(".")
        if len(labels) < 2:
            return False, "Enter a complete domain name, such as example.com.", None

        for label in labels:
            if (
                not label
                or len(label) > 63
                or not re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?", label)
            ):
                return False, "The domain name format is invalid.", None

        return True, "", parsed

    except (ValueError, UnicodeError):
        return False, "The URL format is invalid.", None


def extract_lexical_features(url_string):
    """Extract the eight URL-derived features used by the URL-only model."""
    valid, message, parsed = validate_url(url_string)
    if not valid:
        raise ValueError(message)

    raw_url = url_string.strip()
    host = (parsed.hostname or "").lower().rstrip(".")

    try:
        ipaddress.ip_address(host)
        is_ip = True
    except ValueError:
        is_ip = bool(re.fullmatch(r"0x[0-9a-f]+(?:\.[0-9a-f]+){0,3}", host))

    shortener = any(host == item or host.endswith("." + item) for item in COMMON_SHORTENERS)

    scheme_marker = raw_url.find("://")
    path_start = raw_url.find("/", scheme_marker + 3) if scheme_marker >= 0 else -1
    path_and_after = raw_url[path_start:] if path_start >= 0 else ""
    internal_double_slash = "//" in path_and_after

    
    # Count subdomains only for domain names, not IP addresses.
    if is_ip:
        subdomain_value = 1
    else:
        domain_for_subdomains = host

        if domain_for_subdomains.startswith("www."):
            domain_for_subdomains = domain_for_subdomains[4:]

        dot_count = domain_for_subdomains.count(".")

        if dot_count <= 1:
            subdomain_value = 1
        elif dot_count == 2:
            subdomain_value = 0
        else:
            subdomain_value = -1

    length = len(raw_url)
    if length < 54:
        length_value = 1
    elif length <= 75:
        length_value = 0
    else:
        length_value = -1

    return {
        "having_ip_address": -1 if is_ip else 1,
        "url_length": length_value,
        "shortining_service": -1 if shortener else 1,
        "having_at_symbol": -1 if "@" in raw_url else 1,
        "double_slash_redirecting": -1 if internal_double_slash else 1,
        "prefix_suffix": -1 if "-" in host else 1,
        "having_sub_domain": subdomain_value,
        "https_token": -1 if "https" in host else 1,
    }


def _is_definitive_dns_not_found(error):
    """Only NXDOMAIN/no-data style resolver errors count as a confirmed DNS miss."""
    no_name = getattr(socket, "EAI_NONAME", None)
    no_data = getattr(socket, "EAI_NODATA", None)
    return error.errno in (no_name, no_data)


def check_domain_dns(url_string):
    """Check DNS separately; temporary resolver errors remain 'unknown'."""
    valid, message, parsed = validate_url(url_string)
    if not valid:
        return {"checked": False, "exists": None, "message": message}

    host = parsed.hostname
    try:
        ipaddress.ip_address(host)
        return {"checked": True, "exists": True, "message": "The URL contains a valid IP address."}
    except ValueError:
        pass

    try:
        records = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
        if records:
            return {"checked": True, "exists": True, "message": "A DNS address record was found."}
        return {"checked": False, "exists": None, "message": "DNS returned no usable address; verification is inconclusive."}
    except socket.gaierror as exc:
        if _is_definitive_dns_not_found(exc):
            return {"checked": True, "exists": False, "message": "No DNS address record was found for this hostname."}
        return {"checked": False, "exists": None, "message": "DNS verification is temporarily unavailable."}
    except OSError:
        return {"checked": False, "exists": None, "message": "DNS verification is temporarily unavailable."}


def _public_hostname(host):
    """Resolve a host and reject private, loopback, link-local and reserved targets."""
    try:
        ip = ipaddress.ip_address(host)
        return ip.is_global
    except ValueError:
        pass

    try:
        records = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    except OSError:
        return None

    if not records:
        return None

    for record in records:
        address = record[4][0]
        try:
            if not ipaddress.ip_address(address).is_global:
                return False
        except ValueError:
            return False
    return True




def check_url_availability(url_string, timeout=6):
    """Verify whether a usable public website can be reached."""

    import re

    valid, message, parsed = validate_url(url_string)

    if not valid:
        return {
            "checked": False,
            "exists": None,
            "status_code": None,
            "message": message
        }

    host = parsed.hostname
    public_target = _public_hostname(host)

    if public_target is False:
        return {
            "checked": False,
            "exists": None,
            "status_code": None,
            "message": "Connection to private or non-public network addresses is blocked."
        }

    if public_target is None:
        return {
            "checked": False,
            "exists": None,
            "status_code": None,
            "message": "The hostname could not be resolved."
        }

    response = None

    try:
        response = requests.get(
            parsed.geturl(),
            timeout=timeout,
            allow_redirects=False,
            headers={
                "User-Agent": "PhishGuard-Academic-Scanner/1.0"
            }
        )

        status = response.status_code
        content_type = response.headers.get("Content-Type", "").lower()
        page_text = response.text[:100000].lower()

        # A redirect is not sufficient proof of a usable webpage.
        if status in (301, 302, 303, 307, 308):
            return {
                "checked": False,
                "exists": None,
                "status_code": status,
                "message": "The server redirected the request. The final webpage could not be verified."
            }

        # The requested page does not exist.
        if status in (404, 410):
            return {
                "checked": True,
                "exists": False,
                "status_code": status,
                "message": "The requested webpage was not found."
            }

        # Server-side errors or access restrictions are inconclusive.
        if status >= 400:
            return {
                "checked": False,
                "exists": None,
                "status_code": status,
                "message": "The server returned an HTTP error. A usable webpage could not be verified."
            }

        # Remove HTML tags and normalize visible text.
        visible_text = re.sub(r"<[^>]+>", " ", page_text)
        visible_text = re.sub(r"\s+", " ", visible_text).strip()

        # Common parked-domain indicators.
        parked_phrases = (
            "domain may be for sale",
            "domain maybe for sale",
            "domain is for sale",
            "this domain is for sale",
            "buy this domain",
            "domain parking",
            "parked free",
            "this domain has expired"
        )

        if any(phrase in visible_text for phrase in parked_phrases):
            return {
                "checked": True,
                "exists": False,
                "status_code": status,
                "message": "The domain appears to be parked. No active website was verified."
            }

        # Detect empty or unusable responses.
        if status == 204 or not page_text.strip():
            return {
                "checked": False,
                "exists": None,
                "status_code": status,
                "message": "The server responded, but returned no usable webpage content."
            }

        # Only accept successful webpage-like responses.
        webpage_type = (
            "text/html",
            "application/xhtml+xml"
        )

        if not any(item in content_type for item in webpage_type):
            return {
                "checked": False,
                "exists": None,
                "status_code": status,
                "message": "The server responded, but a usable webpage could not be confirmed."
            }

        return {
            "checked": True,
            "exists": True,
            "status_code": status,
            "message": "A webpage responded successfully and passed basic availability checks."
        }

    except requests.exceptions.Timeout:
        return {
            "checked": False,
            "exists": None,
            "status_code": None,
            "message": "The website connection timed out. Availability could not be verified."
        }

    except requests.exceptions.RequestException:
        return {
            "checked": False,
            "exists": None,
            "status_code": None,
            "message": "The website could not be reached. Availability could not be verified."
        }

    finally:
        if response is not None:
            response.close()

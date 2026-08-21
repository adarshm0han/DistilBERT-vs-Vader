import hashlib
import json
import os
import time
import traceback
from datetime import datetime, timezone
from urllib.parse import parse_qs

import requests
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# ===== Config =====
NEWS_API_TOKEN = os.getenv("NEWS_API_TOKEN", "").strip()
HF_TOKEN = os.getenv("HF_TOKEN", "").strip()
HF_MODEL_ID = os.getenv("HF_MODEL_ID", "amohan78/distilbert_sentiment_model").strip()
HF_URL = f"https://router.huggingface.co/hf-inference/models/{HF_MODEL_ID}"

ALLOWED_COUNTRIES = {"us", "gb", "in", "ca", "au", "de", "fr", "jp", "br", "za"}
DEFAULT_TOP_URL = "https://api.thenewsapi.com/v1/news/top"
SEARCH_URL = "https://api.thenewsapi.com/v1/news/all"
DEFAULT_LIMIT = 30
COUNTRY_LIMIT = 3
LANGUAGE = "en"
CACHE_DIR = "/tmp"

_hf_session = requests.Session()
_hf_session.headers.update({"User-Agent": "distilbert-vs-vader/2.0"})

CORS_HEADERS = {
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Methods": "GET,POST,OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type",
    "Access-Control-Expose-Headers": "X-Resolved-Mode,X-Resolved-Country",
}

analyzer = SentimentIntensityAnalyzer()


def _http_method(event):
    method = event.get("httpMethod")
    if not method:
        method = event.get("requestContext", {}).get("http", {}).get("method")
    return (method or "GET").upper()


def _extract_params(event):
    country = None
    search = None
    flush = None

    qsp = event.get("queryStringParameters") or {}
    if isinstance(qsp, dict):
        country = qsp.get("country", country)
        search = qsp.get("search", search)
        flush = qsp.get("flush", flush)

    raw_body = event.get("body")
    if raw_body:
        try:
            if event.get("isBase64Encoded"):
                import base64

                raw_body = base64.b64decode(raw_body).decode("utf-8", errors="ignore")
            try:
                payload = json.loads(raw_body)
                if isinstance(payload, dict):
                    country = payload.get("country", country)
                    search = payload.get("search", search)
                    flush = payload.get("flush", flush)
            except json.JSONDecodeError:
                form = parse_qs(raw_body, keep_blank_values=False)
                if form.get("country"):
                    country = form["country"][0]
                if form.get("search"):
                    search = form["search"][0]
                if form.get("flush"):
                    flush = form["flush"][0]
        except Exception:
            pass

    country = (country or "").strip().lower() or None
    search = (search or "").strip() or None
    flush = (flush or "").strip() or None
    return country, search, flush


def _am_pm_bucket(dt=None):
    tz = timezone.utc
    now = dt.astimezone(tz) if dt else datetime.now(tz)
    half = "am" if now.hour < 12 else "pm"
    return f"{now:%Y%m%d}_{half}"


def _country_cache_path(country):
    return os.path.join(CACHE_DIR, f"news_cache_country_{country or 'us'}_{_am_pm_bucket()}.json")


def _search_cache_path(search):
    digest = hashlib.sha256((search or "").encode("utf-8")).hexdigest()[:16]
    return os.path.join(CACHE_DIR, f"news_cache_search_{digest}_{_am_pm_bucket()}.json")


def _read_cache(path):
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)
    except Exception:
        return None


def _write_cache(path, payload):
    try:
        with open(path, "w", encoding="utf-8") as file:
            json.dump(payload, file)
    except Exception:
        pass


def _fetch_news(country, search):
    if not NEWS_API_TOKEN:
        raise RuntimeError("NEWS_API_TOKEN environment variable is not configured")

    params = {"api_token": NEWS_API_TOKEN}
    url = DEFAULT_TOP_URL

    if search:
        url = SEARCH_URL
        if "," in search and "|" not in search:
            terms = [term.strip() for term in search.split(",") if term.strip()]
            search_expr = " | ".join(terms) if terms else search
        else:
            search_expr = search
        params["search"] = search_expr
        params["language"] = LANGUAGE
    else:
        cc = country if country in ALLOWED_COUNTRIES else "us"
        params.update(
            {
                "locale": cc,
                "language": LANGUAGE,
                "limit": COUNTRY_LIMIT if country else DEFAULT_LIMIT,
            }
        )

    response = requests.get(url, params=params, timeout=12)
    response.raise_for_status()
    return response.json().get("data", [])


def run_distilbert_inference(text: str):
    """Call Hugging Face Inference Providers and normalize three-class sentiment."""
    if not HF_TOKEN:
        raise RuntimeError("HF_TOKEN environment variable is not configured")
    if not HF_MODEL_ID:
        raise RuntimeError("HF_MODEL_ID environment variable is not configured")

    headers = {
        "Authorization": f"Bearer {HF_TOKEN}",
        "Content-Type": "application/json",
    }
    payload = {"inputs": text[:5000]}

    for attempt in range(4):
        response = _hf_session.post(HF_URL, headers=headers, json=payload, timeout=20)
        if response.status_code in (429, 503) and attempt < 3:
            time.sleep(1.5 * (attempt + 1))
            continue

        response.raise_for_status()
        output = response.json()

        if isinstance(output, list) and output and isinstance(output[0], list):
            candidates = output[0]
        elif isinstance(output, list):
            candidates = output
        elif isinstance(output, dict):
            candidates = [output]
        else:
            raise RuntimeError(f"Unexpected HF payload type: {type(output)}")

        probabilities = {
            str(candidate.get("label", "")).upper(): float(candidate.get("score", 0.0))
            for candidate in candidates
            if isinstance(candidate, dict)
        }
        p_neg = probabilities.get("NEGATIVE", 0.0)
        p_neu = probabilities.get("NEUTRAL", 0.0)
        p_pos = probabilities.get("POSITIVE", 0.0)

        if max(p_neg, p_neu, p_pos) == 0.0:
            raise RuntimeError(f"HF response did not contain expected sentiment labels: {output}")

        best_label, best_probability = max(
            [("NEGATIVE", p_neg), ("NEUTRAL", p_neu), ("POSITIVE", p_pos)],
            key=lambda item: item[1],
        )
        return {
            "label": best_label,
            "score": round(best_probability, 3),
            "compound": round(p_pos - p_neg, 3),
        }

    raise RuntimeError("HF inference failed after retries")


def _distilbert_fallback_from_vader(vader_compound):
    if vader_compound >= 0.05:
        return {
            "label": "POSITIVE",
            "score": round(min(0.95, 0.5 + abs(vader_compound) / 2), 3),
            "compound": round(vader_compound, 3),
            "fallback": "vader",
        }
    if vader_compound <= -0.05:
        return {
            "label": "NEGATIVE",
            "score": round(min(0.95, 0.5 + abs(vader_compound) / 2), 3),
            "compound": round(vader_compound, 3),
            "fallback": "vader",
        }
    return {
        "label": "NEUTRAL",
        "score": 0.5,
        "compound": round(vader_compound, 3),
        "fallback": "vader",
    }


def _analyze_article(article):
    title = article.get("title", "") or ""
    vader_scores = analyzer.polarity_scores(title)

    try:
        distilbert = run_distilbert_inference(title)
    except Exception as error:
        print("HF ERROR:", repr(error))
        traceback.print_exc()
        distilbert = _distilbert_fallback_from_vader(vader_scores["compound"])

    return {
        "title": title,
        "source": article.get("source"),
        "url": article.get("url"),
        "publishedAt": article.get("published_at"),
        "vader": {"compound": vader_scores["compound"]},
        "distilbert": distilbert,
    }


def lambda_handler(event, context):
    method = _http_method(event)

    if method == "OPTIONS":
        return {"statusCode": 204, "headers": CORS_HEADERS, "body": ""}

    country, search, flush = _extract_params(event)

    if search:
        cache_file = _search_cache_path(search)
        resolved_mode = "search"
        resolved_country = ""
    else:
        cc = country if country in ALLOWED_COUNTRIES else "us"
        cache_file = _country_cache_path(cc)
        resolved_mode = "country"
        resolved_country = cc

    cached = None if flush else _read_cache(cache_file)
    if cached is not None:
        return {
            "statusCode": 200,
            "headers": {
                **CORS_HEADERS,
                "X-Resolved-Mode": resolved_mode,
                "X-Resolved-Country": resolved_country,
            },
            "body": json.dumps(cached),
        }

    try:
        raw_articles = _fetch_news(country, search)
        analyzed_articles = [_analyze_article(article) for article in raw_articles]
        response = {"articles": analyzed_articles}
        _write_cache(cache_file, response)
        return {
            "statusCode": 200,
            "headers": {
                **CORS_HEADERS,
                "X-Resolved-Mode": resolved_mode,
                "X-Resolved-Country": resolved_country,
            },
            "body": json.dumps(response),
        }
    except Exception as error:
        print("LAMBDA ERROR:", repr(error))
        traceback.print_exc()
        return {
            "statusCode": 500,
            "headers": CORS_HEADERS,
            "body": json.dumps({"error": str(error)}),
        }

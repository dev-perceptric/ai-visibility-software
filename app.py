import hmac
import json
import os
import re
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from urllib.parse import urlparse

import pandas as pd
import requests
import streamlit as st
from bs4 import BeautifulSoup

st.set_page_config(page_title="Perceptric AI Visibility", page_icon="🔎", layout="wide")

LOGO_URL = "https://perceptric.com/wp-content/uploads/2026/03/Perceptric-_-Logo.png"
USE_WEB = os.getenv("USE_WEB_SEARCH", "true").lower() == "true"
MAX_WORKERS = int(os.getenv("MAX_WORKERS", "8"))

MODELS = {
    "ChatGPT": os.getenv("OPENAI_MODEL", "gpt-5.2"),
    "Claude": os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5"),
    "Gemini": os.getenv("GEMINI_MODEL", "gemini-3-flash-preview"),
    "Perplexity": os.getenv("PERPLEXITY_MODEL", "sonar"),
}
KEY_VARS = {
    "ChatGPT": "OPENAI_API_KEY",
    "Claude": "ANTHROPIC_API_KEY",
    "Gemini": "GEMINI_API_KEY",
    "Perplexity": "PERPLEXITY_API_KEY",
}

KEYWORD_PROMPT = """You are a B2B SEO strategist. Analyze this company website and return JSON only, with no other text.

Website: {url}
Page title: {title}
Meta description: {desc}
Page text: {text}

Return exactly this JSON shape:
{{"brand": "brand name as customers say it", "aliases": ["other names, product names, or spellings"], "category": "one-line description of what the company sells", "keywords": ["20 keywords"]}}

Keyword rules:
- Exactly 20 bottom-of-funnel keywords a buyer types when ready to choose a vendor.
- Every keyword starts with "best" and follows the formula "best [X] software", "best [X] services", or "best [X] tools".
- MECE: each keyword covers a distinct use case, audience, industry, or segment. No overlap and no near duplicates. Together they cover every category this company competes in.
- Use the buyer's language. Never include the brand name.
- All lowercase."""

QUERY_PROMPT = """Recommend me 10 {keyword}.

Answer in markdown. Use a numbered list from 1 to 10. Start each item with the name in bold, followed by one sentence on why you recommend it."""


# ─── Brand styling ─────────────────────────────────────────────────────
st.markdown(
    """
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap" rel="stylesheet">
<style>
html, body, .stApp, .stApp * { font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; }
.stApp { background-color: #F8F8FF; background-image: radial-gradient(rgba(9,67,176,.12) 1.3px, transparent 1.3px); background-size: 24px 24px; }
h1, h2, h3 { font-weight: 500 !important; letter-spacing: -0.02em; color: #0B0D12 !important; }
.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {
  background: #0943B0 !important; color: #FFFFFF !important; border: 2px solid #000000 !important;
  border-radius: 4px !important; font-weight: 500 !important; transition: transform .15s, box-shadow .15s;
}
.stButton > button:hover, .stDownloadButton > button:hover, .stFormSubmitButton > button:hover {
  background: #062E7A !important; transform: translate(-2px,-2px); box-shadow: 4px 4px 0 #000000;
}
[data-testid="stMetric"] { background: #FFFFFF; border: 2px solid #000000; border-radius: 6px; box-shadow: 6px 6px 0 #0943B0; padding: 16px 18px; }
[data-testid="stMetricValue"] { color: #0943B0 !important; font-weight: 500 !important; }
[data-testid="stDataFrame"], [data-testid="stExpander"] { border: 2px solid #000000; border-radius: 6px; background: #FFFFFF; }
.stTabs [aria-selected="true"] { color: #0943B0 !important; }
.pc-logo { height: 36px; width: auto; display: block; margin: 0 0 24px 0; }
</style>
""",
    unsafe_allow_html=True,
)


def logo():
    st.markdown(f'<img class="pc-logo" src="{LOGO_URL}" alt="Perceptric">', unsafe_allow_html=True)


# ─── Password gate ─────────────────────────────────────────────────────
def password_gate():
    password = os.getenv("APP_PASSWORD")
    if not password:
        st.error("Set APP_PASSWORD in your Railway variables.")
        st.stop()
    if st.session_state.get("authed"):
        return
    logo()
    st.title("AI Visibility")
    with st.form("login"):
        entered = st.text_input("Password", type="password")
        if st.form_submit_button("Enter"):
            if hmac.compare_digest(entered, password):
                st.session_state.authed = True
                st.rerun()
            st.error("Wrong password.")
    st.stop()


# ─── Engine calls ──────────────────────────────────────────────────────
def ask_claude(prompt, web=True, max_tokens=2500):
    import anthropic

    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    kwargs = {"model": MODELS["Claude"], "max_tokens": max_tokens, "messages": [{"role": "user", "content": prompt}]}
    if web:
        kwargs["tools"] = [{"type": "web_search_20250305", "name": "web_search", "max_uses": 3}]
    msg = client.messages.create(**kwargs)
    return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")


def ask_openai(prompt):
    from openai import OpenAI

    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    kwargs = {"model": MODELS["ChatGPT"], "input": prompt}
    if USE_WEB:
        kwargs["tools"] = [{"type": "web_search"}]
    return client.responses.create(**kwargs).output_text


def ask_gemini(prompt):
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    config = types.GenerateContentConfig(tools=[types.Tool(google_search=types.GoogleSearch())]) if USE_WEB else None
    return client.models.generate_content(model=MODELS["Gemini"], contents=prompt, config=config).text or ""


def ask_perplexity(prompt):
    from openai import OpenAI

    client = OpenAI(api_key=os.environ["PERPLEXITY_API_KEY"], base_url="https://api.perplexity.ai")
    resp = client.chat.completions.create(model=MODELS["Perplexity"], messages=[{"role": "user", "content": prompt}])
    return resp.choices[0].message.content


ASK = {
    "ChatGPT": ask_openai,
    "Claude": lambda p: ask_claude(p, web=USE_WEB),
    "Gemini": ask_gemini,
    "Perplexity": ask_perplexity,
}


def run_one(engine, keyword):
    prompt = QUERY_PROMPT.format(keyword=keyword)
    last_error = ""
    for _ in range(2):
        try:
            text = ASK[engine](prompt) or ""
            text = re.sub(r"\[\d+\]", "", text)
            return {"engine": engine, "keyword": keyword, "response": text, "error": ""}
        except Exception as e:
            last_error = str(e)[:300]
            time.sleep(2)
    return {"engine": engine, "keyword": keyword, "response": "", "error": last_error}


# ─── Website analysis and keywords ─────────────────────────────────────
def normalize_url(url):
    url = url.strip()
    return url if url.startswith("http") else "https://" + url


def fetch_site(url):
    try:
        r = requests.get(url, timeout=20, headers={"User-Agent": "Mozilla/5.0 (compatible; PerceptricBot/1.0)"})
        soup = BeautifulSoup(r.text, "html.parser")
        for tag in soup(["script", "style", "noscript", "svg"]):
            tag.decompose()
        title = soup.title.get_text(strip=True) if soup.title else ""
        meta = soup.find("meta", attrs={"name": "description"})
        desc = meta.get("content", "") if meta else ""
        text = " ".join(soup.get_text(" ").split())[:8000]
        return title, desc, text
    except Exception:
        return "", "", ""


def parse_json(text):
    text = re.sub(r"```(?:json)?", "", text)
    start, end = text.find("{"), text.rfind("}")
    return json.loads(text[start : end + 1])


def generate_profile(url):
    title, desc, text = fetch_site(url)
    raw = ask_claude(KEYWORD_PROMPT.format(url=url, title=title, desc=desc, text=text or "Not available"), web=not text, max_tokens=2000)
    data = parse_json(raw)
    data["keywords"] = [k.strip().lower() for k in data.get("keywords", []) if k.strip()][:20]
    data["url"] = url
    return data


# ─── Parsing and scoring ───────────────────────────────────────────────
ITEM_RE = re.compile(r"^\s*(?:#+\s*)?(\d{1,2})[.)]\s+(.*)$")


def parse_items(md):
    items = []
    for line in md.splitlines():
        m = ITEM_RE.match(line)
        if not m:
            continue
        rest = m.group(2)
        bold = re.search(r"\*\*(.+?)\*\*", rest)
        name = bold.group(1) if bold else re.split(r"\s[-–:]\s|:", rest)[0]
        name = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", name)
        name = re.sub(r"[\[\]\*`#]", "", name).strip(" :-–")
        if name:
            items.append((int(m.group(1)), name[:80]))
    return items[:15]


def brand_terms(brand, aliases, url):
    host = urlparse(url).netloc.lower().removeprefix("www.")
    root = host.split(".")[0]
    terms = {brand.lower().strip(), host, root} | {a.lower().strip() for a in aliases}
    return sorted(t for t in terms if len(t) >= 3)


def evaluate(text, terms):
    items = parse_items(text)
    rank = None
    for pos, name in items:
        if any(t in name.lower() for t in terms):
            rank = pos
            break
    low = text.lower()
    mentioned = rank is not None or any(re.search(r"(?<![a-z0-9])" + re.escape(t) + r"(?![a-z0-9])", low) for t in terms)
    if rank:
        score = max(10, 110 - 10 * rank)
    elif mentioned:
        score = 25
    else:
        score = 0
    return items, mentioned, rank, score


def norm_name(name):
    return re.sub(r"[^a-z0-9 ]", "", name.lower()).strip()


# ─── Report ────────────────────────────────────────────────────────────
def build_frames(results, terms):
    rows = []
    for r in results:
        items, mentioned, rank, score = evaluate(r["response"], terms) if not r["error"] else ([], False, None, 0)
        rows.append({
            "Engine": r["engine"],
            "Keyword": r["keyword"],
            "Mentioned": "Yes" if mentioned else "No",
            "Rank": rank,
            "Score": score,
            "Top 3": ", ".join(n for _, n in items[:3]),
            "Items": items,
            "Response": r["response"],
            "Error": r["error"],
        })
    df = pd.DataFrame(rows)

    comp = defaultdict(lambda: {"name": "", "count": 0, "engines": set(), "ranks": []})
    for _, row in df.iterrows():
        for pos, name in row["Items"]:
            key = norm_name(name)
            if not key or any(t in name.lower() for t in terms):
                continue
            c = comp[key]
            c["name"] = c["name"] or name
            c["count"] += 1
            c["engines"].add(row["Engine"])
            c["ranks"].append(pos)
    comp_df = pd.DataFrame([
        {"Brand": v["name"], "Mentions": v["count"], "Engines": len(v["engines"]), "Avg rank": round(sum(v["ranks"]) / len(v["ranks"]), 1)}
        for v in comp.values()
    ])
    if not comp_df.empty:
        comp_df = comp_df.sort_values(["Mentions", "Avg rank"], ascending=[False, True]).head(25).reset_index(drop=True)
    return df, comp_df


def engine_summary(df):
    out = []
    for engine, g in df.groupby("Engine"):
        ranked = g["Rank"].dropna()
        out.append({
            "Engine": engine,
            "Visibility score": round(g["Score"].mean(), 1),
            "Mention rate": f"{(g['Mentioned'] == 'Yes').mean() * 100:.0f}%",
            "Avg rank": round(ranked.mean(), 1) if len(ranked) else None,
            "Prompts": len(g),
        })
    return pd.DataFrame(out).sort_values("Visibility score", ascending=False).reset_index(drop=True)


def build_markdown(profile, df, summary, comp_df):
    brand = profile["brand"]
    lines = [
        f"# AI Visibility Report: {brand}",
        "",
        f"Website: {profile['url']}",
        f"Date: {datetime.now():%Y-%m-%d}",
        f"Visibility score: {df['Score'].mean():.1f} / 100",
        f"Mention rate: {(df['Mentioned'] == 'Yes').mean() * 100:.0f}%",
        "",
        "## Score by engine",
        "",
        "| Engine | Visibility score | Mention rate | Avg rank |",
        "|---|---|---|---|",
    ]
    for _, s in summary.iterrows():
        lines.append(f"| {s['Engine']} | {s['Visibility score']} | {s['Mention rate']} | {s['Avg rank'] if pd.notna(s['Avg rank']) else '-'} |")
    if not comp_df.empty:
        lines += ["", "## Top competitors", "", "| Brand | Mentions | Engines | Avg rank |", "|---|---|---|---|"]
        for _, c in comp_df.iterrows():
            lines.append(f"| {c['Brand'].replace('|', '/')} | {c['Mentions']} | {c['Engines']} | {c['Avg rank']} |")
    for engine, g in df.groupby("Engine"):
        lines += ["", f"## {engine}", "", "| Keyword | Mentioned | Rank | Score |", "|---|---|---|---|"]
        for _, r in g.iterrows():
            lines.append(f"| {r['Keyword']} | {r['Mentioned']} | {int(r['Rank']) if pd.notna(r['Rank']) else '-'} | {r['Score']} |")
        for _, r in g.iterrows():
            lines += ["", f"### {r['Keyword']}", "", r["Response"] or f"Error: {r['Error']}"]
    return "\n".join(lines)


def render_report(profile, df, comp_df):
    summary = engine_summary(df)
    ranked = df["Rank"].dropna()

    st.header(f"Report for {profile['brand']}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Visibility score", f"{df['Score'].mean():.1f}")
    c2.metric("Mention rate", f"{(df['Mentioned'] == 'Yes').mean() * 100:.0f}%")
    c3.metric("Avg rank when listed", f"{ranked.mean():.1f}" if len(ranked) else "-")
    c4.metric("Prompts run", len(df))

    errors = df[df["Error"] != ""]
    if len(errors):
        st.warning(f"{len(errors)} prompts failed. See the engine tabs for details.")

    engines = list(summary["Engine"])
    tabs = st.tabs(["Summary"] + engines + ["Competitors", "Keywords"])

    with tabs[0]:
        st.dataframe(summary, use_container_width=True, hide_index=True)
        st.bar_chart(summary.set_index("Engine")["Visibility score"], color="#0943B0")

    for i, engine in enumerate(engines, start=1):
        with tabs[i]:
            g = df[df["Engine"] == engine]
            st.dataframe(g[["Keyword", "Mentioned", "Rank", "Score", "Top 3"]], use_container_width=True, hide_index=True)
            for _, r in g.iterrows():
                label = f"{r['Keyword']}  ·  {'#' + str(int(r['Rank'])) if pd.notna(r['Rank']) else r['Mentioned']}"
                with st.expander(label):
                    if r["Error"]:
                        st.error(r["Error"])
                    else:
                        st.markdown(r["Response"])

    with tabs[-2]:
        if comp_df.empty:
            st.info("No competitors found.")
        else:
            st.dataframe(comp_df, use_container_width=True, hide_index=True)

    with tabs[-1]:
        pivot = df.pivot_table(index="Keyword", columns="Engine", values="Score", aggfunc="mean")
        pivot["Average"] = pivot.mean(axis=1).round(1)
        st.dataframe(pivot.sort_values("Average", ascending=False), use_container_width=True)

    slug = re.sub(r"[^a-z0-9]+", "-", profile["brand"].lower()).strip("-")
    d1, d2 = st.columns(2)
    d1.download_button(
        "Download CSV",
        df.drop(columns=["Items"]).to_csv(index=False).encode(),
        file_name=f"{slug}-ai-visibility.csv",
        mime="text/csv",
    )
    d2.download_button(
        "Download Markdown report",
        build_markdown(profile, df, summary, comp_df).encode(),
        file_name=f"{slug}-ai-visibility.md",
        mime="text/markdown",
    )


# ─── App ───────────────────────────────────────────────────────────────
password_gate()
logo()
st.title("AI Visibility")

available = [e for e, var in KEY_VARS.items() if os.getenv(var)]
if "Claude" not in available:
    st.error("Set ANTHROPIC_API_KEY in your Railway variables. Claude generates the keywords.")
    st.stop()

with st.form("site"):
    website = st.text_input("Website", placeholder="momos.com")
    go = st.form_submit_button("Generate keywords")

if go and website:
    with st.spinner("Claude is reading the website and building keywords..."):
        try:
            st.session_state.profile = generate_profile(normalize_url(website))
            st.session_state.pop("results", None)
        except Exception as e:
            st.error(f"Keyword generation failed: {str(e)[:300]}")

profile = st.session_state.get("profile")
if profile:
    st.subheader("Review before you run")
    col1, col2 = st.columns(2)
    profile["brand"] = col1.text_input("Brand name", profile.get("brand", ""))
    aliases = col2.text_input("Aliases (comma separated)", ", ".join(profile.get("aliases", [])))
    profile["aliases"] = [a.strip() for a in aliases.split(",") if a.strip()]
    st.caption(profile.get("category", ""))
    kw_text = st.text_area("Keywords (one per line)", "\n".join(profile["keywords"]), height=360)
    keywords = [k.strip() for k in kw_text.splitlines() if k.strip()]
    engines = st.multiselect("Engines", available, default=available)
    st.caption(f"{len(keywords)} keywords × {len(engines)} engines = {len(keywords) * len(engines)} API calls")

    if st.button("Run visibility check", disabled=not (keywords and engines)):
        jobs = [(e, k) for e in engines for k in keywords]
        results, bar = [], st.progress(0.0, text="Asking the AI engines...")
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
            futures = [ex.submit(run_one, e, k) for e, k in jobs]
            for i, f in enumerate(as_completed(futures), start=1):
                results.append(f.result())
                bar.progress(i / len(jobs), text=f"{i} of {len(jobs)} answers received")
        bar.empty()
        terms = brand_terms(profile["brand"], profile["aliases"], profile["url"])
        df, comp_df = build_frames(results, terms)
        st.session_state.results = (df, comp_df)

if st.session_state.get("results") and profile:
    df, comp_df = st.session_state.results
    render_report(profile, df, comp_df)

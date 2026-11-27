import os
import re
import time
from collections import deque
from typing import List, Optional

import pandas as pd
import requests
import streamlit as st
from bs4 import BeautifulSoup
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

MODEL_PRESETS = {
    "llama-3.1-8b-instant": {
        "rpm": 30,
        "tpm": 6000,
        "context": 131072,
        "max_out": 131072,
    },
    "llama-3.3-70b-versatile": {
        "rpm": 30,
        "tpm": 12000,
        "context": 131072,
        "max_out": 32768,
    },
    "openai/gpt-oss-120b": {
        "rpm": 1000,
        "tpm": 250000,
        "context": 131072,
        "max_out": 65536,
    },
    "openai/gpt-oss-20b": {
        "rpm": 1000,
        "tpm": 250000,
        "context": 131072,
        "max_out": 65536,
    },
}
CUSTOM = "Custom model..."
DEFAULT_PRESET = {"rpm": 30, "tpm": 6000, "context": 131072, "max_out": 8192}

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)
OUTPUT_COLS = ["name", "email", "research_field", "research_interests", "department"]


# Data models
class ProfessorInfo(BaseModel):
    """Information about a professor."""

    name: Optional[str] = Field(
        default=None, description="The full name of the professor."
    )
    email: Optional[str] = Field(
        default=None, description="The email address of the professor."
    )
    research_field: Optional[str] = Field(
        default=None,
        description="Main research field/direction(s) listed for the professor, joined with '; ' if several (prefer AI-related areas when several are listed).",
    )
    research_interests: Optional[str] = Field(
        default=None,
        description="Specific research topics/interests mentioned (e.g. in the bio), joined with '; '.",
    )
    department: Optional[str] = Field(
        default=None, description="The department of the professor."
    )


class ExtractionData(BaseModel):
    """Extracted information about professors."""

    professor_info: List[ProfessorInfo] = Field(
        description="The list of extracted professor information."
    )


parser = PydanticOutputParser(pydantic_object=ExtractionData)

LANG_OPTIONS = {
    "Keep original language": "Keep all values in the language used on the page (e.g. Chinese names and fields stay in Chinese).",
    "Translate to English": "Write all values in English (translate Chinese or other languages). For names, give the romanised "
    "name and keep the original characters in parentheses.",
}

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are an expert at extracting key information about professors from web page text. "
            "The page text may be in any language (for example Chinese) and may contain menus and navigation links; ignore those. "
            "Only extract information that is explicitly present in the text. "
            "If the page is one professor's personal homepage, return exactly one entry. "
            "Use the labels on the page to find fields (e.g. 研究方向 = research direction, 单位/学院 = department, "
            "邮箱 = email, 姓名 = name). "
            "Only give an email if a real address (containing '@') appears; if it is hidden or encrypted, use null. "
            "{language_instruction} "
            "If nothing can be found, return an empty professor_info list. "
            "Respond with a single valid JSON object only.\n{format_instructions}",
        ),
        (
            "human",
            "Extract the professor's name, email, research field, research interests, "
            "and department from the following page text:\n\n{text}",
        ),
    ]
).partial(format_instructions=parser.get_format_instructions())


# Rate limiter (sliding 60s window for requests AND tokens)
class RateLimiter:
    def __init__(self, rpm: int, tpm: int, min_delay: float = 0.0):
        self.rpm, self.tpm, self.min_delay = (
            max(1, rpm),
            max(1, tpm),
            max(0.0, min_delay),
        )
        self.events = deque()
        self.last = 0.0

    def _purge(self, now):
        while self.events and now - self.events[0][0] >= 60:
            self.events.popleft()

    def acquire(self, est_tokens: int, on_wait=None):
        """Block until a request of est_tokens fits in both limits."""
        while True:
            now = time.time()
            self._purge(now)
            used = sum(e[1] for e in self.events)
            wait = 0.0
            if len(self.events) >= self.rpm:
                wait = max(wait, self.events[0][0] + 60 - now)
            if self.events and used + est_tokens > self.tpm:
                running = used
                for ts, tk in self.events:
                    running -= tk
                    if running + est_tokens <= self.tpm:
                        wait = max(wait, ts + 60 - now)
                        break
                else:
                    wait = max(wait, self.events[-1][0] + 60 - now)
            wait = max(wait, self.last + self.min_delay - now)
            if wait <= 0:
                break
            if on_wait:
                on_wait(wait)
            time.sleep(min(wait, 1.0))
        event = [time.time(), est_tokens]
        self.events.append(event)
        self.last = event[0]
        return event

    @staticmethod
    def settle(event, actual_tokens: int):
        event[1] = actual_tokens


def retry_after_seconds(msg: str) -> Optional[float]:
    m = re.search(r"try again in ([\d.]+)\s*(ms|s|m)\b", msg)
    if not m:
        return None
    val, unit = float(m.group(1)), m.group(2)
    return val / 1000 if unit == "ms" else val * 60 if unit == "m" else val


def estimate_tokens(text: str) -> int:
    """Rough estimate: CJK characters ~1.2 tokens each, other text ~3.5 chars/token."""
    cjk = len(re.findall(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]", text))
    return int(cjk * 1.2 + (len(text) - cjk) / 3.5) + 1


# Page fetching
def clean_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return re.sub(r"\.{2,}", ".", text)


def fetch_direct(url: str, timeout: int) -> str:
    r = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=timeout)
    r.raise_for_status()
    declared = "charset" in r.headers.get("content-type", "").lower()
    soup = BeautifulSoup(
        r.content, "html.parser", from_encoding=r.encoding if declared else None
    )
    emails = [
        a["href"].replace("mailto:", "").split("?")[0]
        for a in soup.select('a[href^="mailto:"]')
    ]
    for tag in soup(["script", "style", "noscript", "svg", "nav", "footer"]):
        tag.decompose()
    text = soup.get_text(" ", strip=True)
    if emails:
        text += " Emails found on page: " + ", ".join(dict.fromkeys(emails))
    return clean_text(text)


def fetch_jina(url: str, timeout: int) -> str:
    r = requests.get(
        "https://r.jina.ai/" + url, headers={"User-Agent": USER_AGENT}, timeout=timeout
    )
    r.raise_for_status()
    r.encoding = "utf-8"
    return clean_text(r.text)


def fetch_page(url: str, mode: str, timeout: int) -> str:
    if mode == "Jina Reader only":
        return fetch_jina(url, timeout)
    if mode == "Direct only":
        return fetch_direct(url, timeout)
    try:
        text = fetch_direct(url, timeout)
        if len(text) >= 300:
            return text
    except Exception:
        pass
    return fetch_jina(url, timeout)


# LLM call with rate limiting + retries
def extract(model, limiter, text, max_out, max_retries, on_wait, budget):
    """Call the LLM with rate limiting. `budget` = {"chars": int} is shared across
    URLs and shrinks automatically when Groq answers 413 (request too large)."""
    attempt, shrinks = 0, 0
    while True:
        est_text = estimate_tokens(text)
        if est_text > budget["tokens"]:
            text = text[: int(len(text) * budget["tokens"] / est_text)]
        messages = prompt.format_messages(
            text=text, language_instruction=budget.get("lang_instr", "")
        )
        out_est = int(
            budget.get("out_avg", min(max_out, 800)) * 1.3
        )  # learned from real replies
        est = estimate_tokens(" ".join(m.content for m in messages)) + min(
            max_out, max(out_est, 200)
        )
        event = limiter.acquire(est, on_wait)
        try:
            ai = model.invoke(messages)
            budget["last_raw"] = str(ai.content)
            usage = getattr(ai, "usage_metadata", None) or {}
            limiter.settle(event, usage.get("total_tokens", est))
            out_tok = usage.get("output_tokens")
            if out_tok:
                prev = budget.get("out_avg")
                budget["out_avg"] = (
                    out_tok if prev is None else 0.7 * prev + 0.3 * out_tok
                )
            return parser.parse(ai.content)
        except Exception as e:
            msg = str(e)
            low = msg.lower()

            if "413" in msg or "request too large" in low:
                limiter.settle(event, 0)
                m = re.search(r"Limit (\d+), Requested (\d+)", msg)
                if m:
                    limit, req = int(m.group(1)), int(m.group(2))
                    limiter.tpm = min(limiter.tpm, int(limit * 0.9))
                    if limit <= max_out + 300:
                        raise RuntimeError(
                            f"Your tier's limit ({limit} tokens/request) is smaller than 'Max output "
                            f"tokens' ({max_out}). Lower max output tokens in the sidebar."
                        ) from e
                    ratio = (limit - max_out) / max(1, req - max_out) * 0.85
                else:
                    ratio = 0.5
                new_tokens = int(estimate_tokens(text) * ratio)
                shrinks += 1
                if shrinks > 4 or new_tokens < 150:
                    raise
                budget["tokens"] = new_tokens
                if on_wait:
                    on_wait(
                        0,
                        reason=f"request too large, shrinking page text to ~{new_tokens} tokens",
                    )
                continue

            # ---- 429 / other errors: wait and retry ----
            if attempt >= max_retries:
                raise
            is_429 = "429" in msg or "rate limit" in low
            delay = retry_after_seconds(msg) if is_429 else None
            delay = (delay + 1) if delay else min(2**attempt * 2, 30)
            if on_wait:
                on_wait(
                    delay,
                    reason=(
                        "rate limited by Groq"
                        if is_429
                        else f"retrying after error: {msg[:80]}"
                    ),
                )
            time.sleep(delay)
            attempt += 1


# UI
st.set_page_config(page_title="Professor Info Extractor", page_icon="🎓", layout="wide")
st.title("🎓 Professor Info Extractor")
st.caption("Scrape professor profile pages and extract structured info with Groq LLMs.")

with st.sidebar:
    st.header("⚙️ Groq settings")
    api_key = st.text_input(
        "Groq API key",
        type="password",
        value=os.environ.get("GROQ_API_KEY", ""),
        help="Get one at https://console.groq.com/keys. Kept in memory only for this session.",
    )

    choice = st.selectbox("Model", list(MODEL_PRESETS) + [CUSTOM])
    if choice == CUSTOM:
        model_name = st.text_input(
            "Model name", placeholder="e.g. llama-3.1-8b-instant"
        ).strip()
        preset = DEFAULT_PRESET
    else:
        model_name, preset = choice, MODEL_PRESETS[choice]
    k = model_name or "custom"

    st.subheader("⏱️ Rate limits")
    st.caption("Match these to your plan: console.groq.com/settings/limits")
    rpm = st.number_input(
        "Requests per minute (RPM)", 1, 100000, preset["rpm"], key=f"rpm_{k}"
    )
    tpm = st.number_input(
        "Tokens per minute (TPM)",
        100,
        10_000_000,
        preset["tpm"],
        step=500,
        key=f"tpm_{k}",
    )
    safety = st.slider(
        "Safety margin",
        50,
        100,
        80,
        5,
        format="%d%%",
        help="Use only this % of your limits to stay clear of 429 errors.",
    )
    min_delay = st.number_input("Min. delay between requests (s)", 0.0, 120.0, 0.0, 0.5)
    max_retries = st.slider("Max retries on error / 429", 0, 10, 4)

    st.subheader("🧠 Request size")
    max_out = st.number_input(
        "Max output tokens",
        128,
        int(preset["max_out"]),
        min(2048, preset["max_out"]),
        step=128,
        key=f"out_{k}",
    )
    default_in = int(max(500, min(3000, (tpm * safety / 100) - max_out)))
    max_in = st.number_input(
        "Max input tokens per page",
        200,
        int(preset["context"]),
        default_in,
        step=500,
        key=f"in_{k}_{tpm}_{safety}",
        help="Page text beyond this is truncated so one request never exceeds your TPM. Profile info is usually in the first few thousand tokens. The app also shrinks this automatically if Groq replies 413.",
    )
    json_mode = st.checkbox(
        "Use JSON mode",
        value=True,
        help="Forces valid JSON output. Turn off if your model doesn't support it.",
    )
    temperature = st.slider("Temperature", 0.0, 1.0, 0.0, 0.1)

    st.subheader("🌐 Fetching")
    fetch_mode = st.radio(
        "Page fetch mode",
        ["Auto (direct, fallback to Jina)", "Direct only", "Jina Reader only"],
    )
    timeout = st.slider("Request timeout (s)", 5, 120, 30)
    out_lang = st.selectbox(
        "Output language",
        list(LANG_OPTIONS),
        help="Pages in Chinese etc.: keep the original text, or translate to English.",
    )
    multi = st.checkbox(
        "One row per professor found on a page",
        value=False,
        help="Off = keep only the first professor per URL (original behaviour).",
    )

# Input
st.subheader("1. Provide URLs")
tab_csv, tab_paste = st.tabs(["Upload CSV", "Paste URLs"])
df_in = None

with tab_csv:
    up = st.file_uploader("CSV with a column of profile links", type="csv")
    if up:
        raw = pd.read_csv(up, encoding="utf-8")
        link_col = st.selectbox(
            "Link column",
            raw.columns,
            index=list(raw.columns).index("link") if "link" in raw.columns else 0,
        )
        df_in = (
            raw.rename(columns={link_col: "link"}) if link_col != "link" else raw.copy()
        )

with tab_paste:
    pasted = st.text_area("One URL per line", height=150)
    if pasted.strip() and df_in is None:
        df_in = pd.DataFrame(
            {"link": [u.strip() for u in pasted.splitlines() if u.strip()]}
        )

if df_in is not None:
    df_in = df_in.dropna(subset=["link"]).reset_index(drop=True)
    st.write(f"**{len(df_in)} URLs loaded**")
    st.dataframe(df_in.head(10), width="stretch")

    eff_rpm = max(1, int(rpm * safety / 100))
    eff_tpm = max(1, int(tpm * safety / 100))
    est_per_req = max_in + 400 + max_out
    per_min = max(1, min(eff_rpm, eff_tpm // est_per_req))
    st.info(
        f"Effective limits: **{eff_rpm} RPM / {eff_tpm:,} TPM**. Worst-case ≈ "
        f"**{per_min} pages/min**, so ≈ **{len(df_in) / per_min:.1f} min** for {len(df_in)} URLs "
        "(usually faster, since most pages are shorter than the cap). If Groq reports a lower limit "
        "for your tier, the app adopts it automatically and will go slower - set your real TPM in the "
        "sidebar to see an accurate estimate."
    )

# Run
st.subheader("2. Extract")
run = st.button(
    "🚀 Start extraction",
    type="primary",
    disabled=df_in is None or not api_key or not model_name,
)
if not api_key:
    st.warning("Enter your Groq API key in the sidebar.")
if run:
    model_kwargs = {}
    if json_mode:
        model_kwargs["response_format"] = {"type": "json_object"}
    llm_kwargs = {"model_kwargs": model_kwargs} if model_kwargs else {}
    if model_name.startswith("openai/gpt-oss"):
        llm_kwargs["reasoning_effort"] = "low"
    budget = {"tokens": int(max_in), "lang_instr": LANG_OPTIONS[out_lang]}
    llm = ChatGroq(
        api_key=api_key,
        model=model_name,
        temperature=temperature,
        max_tokens=int(max_out),
        max_retries=0,
        **llm_kwargs,
    )
    limiter = RateLimiter(eff_rpm, eff_tpm, min_delay)

    rows, progress = [], st.progress(0.0)
    status, table_slot, log_slot = st.empty(), st.empty(), st.empty()
    log: List[str] = []

    def add_log(line):
        log.append(line)
        log_slot.code("\n".join(log[-12:]), language=None)

    total = len(df_in)
    for i, rec in df_in.iterrows():
        url = rec["link"]
        base = {c: rec[c] for c in df_in.columns}
        status.write(f"**[{i + 1}/{total}]** {url}")

        def on_wait(sec, reason="waiting for rate limit"):
            status.write(
                f"**[{i + 1}/{total}]** {url}  \n⏳ {reason} ({sec:.0f}s) "
                f"- active limit: {limiter.tpm:,} TPM / {limiter.rpm} RPM"
            )

        try:
            text = fetch_page(url, fetch_mode, timeout)
            if not text:
                raise ValueError("Page returned no text")
            result = extract(
                llm, limiter, text, int(max_out), max_retries, on_wait, budget
            )
            profs = result.professor_info
            if not profs:
                rows.append({**base, "status": "no professor info found"})
                add_log(
                    f"– {url}: nothing found | sent ~{estimate_tokens(text)} tokens | "
                    f"page starts: {text[:100]!r} | model replied: {budget.get('last_raw', '')[:150]!r}"
                )
            else:
                for p in (profs if multi else profs[:1]):
                    rows.append({**base, **p.model_dump(), "status": "ok"})
                add_log(f"✓ {url}: {profs[0].name}")
        except Exception as e:
            rows.append({**base, "status": f"error: {str(e)[:150]}"})
            add_log(f"✗ {url}: {str(e)[:120]}")

        out = pd.DataFrame(rows)
        for c in OUTPUT_COLS:
            if c not in out:
                out[c] = None
        table_slot.dataframe(out, width="stretch")
        progress.progress((i + 1) / total)
        st.session_state["result"] = out

    status.success(f"Done: processed {total} URLs.")

# Download
if "result" in st.session_state:
    st.subheader("3. Download")
    res = st.session_state["result"]
    st.download_button(
        "⬇️ Download CSV",
        res.to_csv(index=False).encode("utf-8"),
        "updated_professors.csv",
        "text/csv",
    )

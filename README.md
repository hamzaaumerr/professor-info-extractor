# 🎓 Professor Info Extractor
 
A Streamlit app that scrapes professor profile pages and uses a [Groq](https://groq.com) LLM to extract **name, email, research field, research interests and department** into a CSV.

## Live Demo
**[https://profesor-info-extractor.streamlit.app/](https://profesor-info-extractor.streamlit.app/)**

No setup needed. Enter your own Groq API key in the sidebar and run it in the browser.

## Features
- Bring your own Groq API key, entered in the sidebar and never stored
- Model presets (`llama-3.1-8b-instant`, `llama-3.3-70b-versatile`, `openai/gpt-oss-120b`, `openai/gpt-oss-20b`) or any custom Groq model name
- Configurable rate limits (RPM, TPM, safety margin, delay, retries) with a sliding 60-second window
- Automatic handling of Groq `429` (waits and retries) and `413` (shrinks page text to fit your tier)
- Works with non-English pages (e.g. Chinese); keep the original language or translate to English
- CSV upload or pasted URLs, live progress and CSV download

## Setup
Requires Python 3.9+ and a [Groq API key](https://console.groq.com/keys).

```bash
git clone https://github.com/hamzaaumerr/professor-info-extractor.git
cd professor-info-extractor
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Optional: pre-fill the key with the `GROQ_API_KEY` environment variable.

## Usage
1. Enter your Groq API key and choose a model in the sidebar.
2. Set RPM/TPM to match your plan ([check your limits](https://console.groq.com/settings/limits)).
3. Upload a CSV or paste one URL per line.
4. Click **Start extraction**, then **Download CSV**.
**Input:** a CSV with a column of profile URLs (auto-detected if named `link`). Other columns are kept.

**Output:** your columns plus:

| Column | Description |
|---|---|
| `name`, `email`, `research_field`, `research_interests`, `department` | Extracted data (`email` only if a real address is on the page) |
| `status` | `ok`, `no professor info found`, or `error: <message>` |
 
By default only the first professor per page is kept. Enable *One row per professor found on a page* for faculty-list pages.

## Settings
| Setting | Description |
|---|---|
| RPM / TPM | Your plan's limits. Presets for the Llama models are conservative placeholders and gpt-oss uses paid-tier values, so adjust them for your account |
| Safety margin | Use only this % of your limits (default 80%) |
| Min. delay / Max retries | Extra pause between requests / retries on errors |
| Max output tokens | Cap on the reply (default 2048; reasoning models need headroom) |
| Max input tokens per page | Page text is truncated to this size (default ≤ 3,000) |
| JSON mode | Forces valid JSON; disable if a custom model doesn't support it |
| Fetch mode | *Auto* (direct, then [Jina Reader](https://jina.ai/reader) fallback), *Direct only*, or *Jina Reader only* |
| Output language | Keep original or translate to English |

## Troubleshooting
| Problem | Fix |
|---|---|
| `413 Request too large` | Your tier's TPM is lower than the preset. The app adapts automatically; set your real TPM in the sidebar to avoid it |
| Long waits between URLs | TPM is small relative to request size. Lower *Max input/output tokens* or use a model with higher limits |
| "nothing found" | Check the log line (tokens sent, page start, model reply). Try *Jina Reader only* or a larger model |
| `reasoning_effort` / `model_kwargs` validation error | `pip install -U langchain-groq` |
| `use_container_width` warning | `pip install -U streamlit` |

## Limitations
- No browser is used, so content rendered or decrypted by JavaScript (e.g. encrypted emails on some university sites) is not available.
- URLs are processed sequentially to respect rate limits.
- LLM output can be wrong; spot-check results.
- Results live in the browser session only; download the CSV when finished.

## Privacy
- The API key is held in memory for the session and sent only to Groq.
- Page text is sent to Groq. In Jina Reader mode, URLs are also sent to `r.jina.ai`.
- Respect each site's terms of use and applicable privacy laws when collecting personal data.
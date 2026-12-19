# Incident Response Agent (memory-powered)

When production goes down, engineers waste time rediscovering fixes. This agent remembers past
incidents (root causes, what worked, which fixes failed, which runbooks helped) and uses that
memory to suggest a plan for new incidents. It only **suggests**; it never runs commands on any system.

**Stack:** Python 3.10+, FastAPI, uvicorn, python-dotenv, Hindsight Cloud (`hindsight-client`),
Groq (`openai/gpt-oss-120b`), plain HTML/CSS/JS.

## How it works

1. You enter a service, severity, symptoms and error logs.
2. With memory ON, the app recalls similar past incidents from Hindsight (bank `incident-response`).
3. The incident and a small set of recalled memories go to Groq in JSON mode. The reply is validated
   (one retry if invalid) and returns `likely_root_cause`, `steps`, `runbook`, `avoid`,
   `matched_incident_ids` and `confidence`.
4. Only incident IDs that were actually recalled can be cited. If nothing matches, the UI says so.
5. When you click **Resolve** and enter the real cause, what worked and what failed, that is saved to
   Hindsight as a new memory, so the next similar incident uses it.

## Features

- **Memory ON/OFF** toggle and a side-by-side **Compare** view, with response times and a summary of what memory changed.
- **Recalled memories** panel, plus a one-line reason for each matched incident ("why this matched").
- **Ask your incident memory**: ask a question across all past incidents (uses Hindsight reflect). Sources are real incident IDs only.
- **Runbook scoreboard** on the History page: how often each runbook worked, partly worked or failed. When you resolve an incident you record whether the runbook worked.
- **Connection badges** in the header show whether Hindsight and Groq are reachable (click to re-check).

## Setup

```bash
python -m venv .venv
# Windows:    .venv\Scripts\activate
# Mac/Linux:  source .venv/bin/activate
pip install -r requirements.txt
```

Create `.env` from the template and add your keys:

```bash
cp .env.example .env        # Windows: copy .env.example .env
```

```
HINDSIGHT_API_KEY=...
GROQ_API_KEY=...
```

Keys live only in `.env`, which is git-ignored. Never put them in the frontend or commit them.

Check both connections, seed the memory, verify recall, then start the app:

```bash
python app.py              # expect two [PASS] lines
python seed.py             # creates the bank, stores 12 incidents (takes a few minutes)
python seed.py test        # expect 4/4 recall tests passed
python seed.py reseed      # only after upgrading from an older version, to re-save incidents with runbook outcomes
uvicorn app:app --port 8000
```

Open http://localhost:8000. `python seed.py` is safe to run again: stored incidents are skipped,
and each incident is saved under its own ID, so nothing is duplicated.

## Files

| File | Purpose |
|---|---|
| `app.py` | FastAPI app, Hindsight recall/retain, Groq analysis, validation |
| `seed.py` | Creates the bank and stores `incidents.json`; `python seed.py test` checks recall |
| `incidents.json` | 12 fictional incidents. Incidents resolved in the console are appended here |
| `static/index.html` | Incident console (analyze, compare, resolve, memory toggle, recalled memories) |
| `static/history.html` | Past incidents: search, severity filter, details |

API: `POST /api/analyze`, `POST /api/compare`, `POST /api/resolve`, `POST /api/ask`,
`GET /api/incidents`, `GET /api/runbooks`, `GET /api/health`. Interactive docs at `/docs`.

## 60-second demo script

**Before you present:** run `python seed.py` and `python seed.py test`, open the console once and
run **Compare memory** as a warm-up, then reload the page. The AI calls take several seconds, so
keep talking while they run.

| Time | Do | Say |
|---|---|---|
| 0:00 | Show the console | "At 2 a.m. the on-call engineer sees an outage they may have fixed before. Today that knowledge is lost in old tickets and chat threads. Our agent remembers." |
| 0:10 | Click **Load sample**, then **Compare memory** | "Same incident, two answers. Left: no memory, a generic checklist. Right: with memory." |
| 0:25 | Point at the recalled memories panel and the **Avoid** list on the right | "It recalled our checkout and order-service pool incidents and cites them by ID. It also warns that raising the pool size made things worse last time." |
| 0:40 | Click **Resolve**, enter: cause `Nightly export job held database connections`; worked `Moved export to the read replica`; failed `Restarting pods`; save | "We fixed it. We record the real cause, what worked and what failed. That becomes a new memory." |
| 0:50 | Enter a new incident: service `export-service`, SEV2, symptoms `API timeouts when the nightly export starts`, logs `connection pool timeout`; click **Analyze** | "A similar incident later. The agent now cites the incident we just resolved." |
| 0:55 | Type a question in **Ask your incident memory**, or open **History** to show the runbook scoreboard | "And it is queryable: which fixes failed before, which runbooks we can trust. The more we resolve, the less we rediscover." |

## Troubleshooting

| Problem | Fix |
|---|---|
| `Missing in .env` | Create `.env` from `.env.example` and add both keys |
| `API key was rejected` | Check the key and that there are no spaces or quotes around it |
| `Could not reach the API` | Check your internet connection. If only Hindsight fails, check the base URL in the current Hindsight docs and update `HINDSIGHT_URL` in `app.py` |
| `Rate limit reached` | Wait a minute and retry. Free tiers have token limits, so recalled context is kept small |
| `seed.py` stops partway | Run it again. Stored incidents are skipped and it continues |
| `seed.py test` fails | Memory extraction can take a moment. Wait a minute and rerun. If it still fails, share the output |
| Model error from Groq | Confirm `openai/gpt-oss-120b` is still available on your Groq account |

**Resetting the demo:** removing resolved entries from `incidents.json` clears the History page but
does not remove them from Hindsight. To start the memory completely fresh, delete the bank from the
Hindsight dashboard and run `python seed.py` again.

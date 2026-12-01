# HireSignal

[![tests](https://github.com/PatnSuraj/hiresignal-repo/actions/workflows/tests.yml/badge.svg)](https://github.com/PatnSuraj/hiresignal-repo/actions/workflows/tests.yml) ![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue) ![License: MIT](https://img.shields.io/badge/license-MIT-green)

An AI job-search copilot that runs on your Mac. It finds jobs, decides which ones are worth your time using a model trained on your own choices, writes a tailored resume and cover letter for each, fills in the application form, and tracks every application through follow-ups. **You make the final call and click Submit.**

![HireSignal dashboard: today's ready-to-apply jobs, weekly goal and streak](docs/screenshots/today.png)

**Highlights**
- Finds Halifax, Nova Scotia and remote-Canada jobs (Adzuna and Jooble APIs, company job boards, job-alert emails), only when you start a search
- Fake-job classifier: 0.96 ROC-AUC, tested on companies it never saw in training
- Ranking model that learns from your own Apply and Skip decisions
- Tailored resume and cover letter for each job (PDF and Word); every AI-reworded line is fact-checked against your master resume
- One-click applications with a browser form-filler. You do any CAPTCHA yourself, and it never automates LinkedIn, Indeed or SimplyHired
- **Ask HireSignal**: a Claude tool-use assistant that changes filters and settings from plain English
- Recruiters page, follow-up reminders, market insights, and a connections check that explains API errors in plain words

**Stack:** Python, scikit-learn, FastAPI, Playwright, SQLite, Anthropic API, vanilla JS dashboard (no build step), macOS Keychain for keys.

## Screenshots

| | |
| --- | --- |
| ![Search jobs](docs/screenshots/search.png) **Search jobs**: keywords, places and age, with each API's free searches left today | ![Ready to apply](docs/screenshots/ready-to-apply.png) **Ready to apply**: match score, location tier, fake-job risk and tailored documents |
| ![Ask HireSignal](docs/screenshots/ask-hiresignal.png) **Ask HireSignal**: plain-English changes to filters and settings, with undo | ![Quick find](docs/screenshots/quick-find.png) **Quick find (⌘K)**: jump to any page or job, or search the job sites |
| ![Recruiters](docs/screenshots/recruiters.png) **Recruiters**: Halifax agencies and employers, a pitch written from your resume, follow-ups | ![Market insights](docs/screenshots/market-insights.png) **Market insights**: postings per week, roles, salaries, skills gap |
| ![My filters](docs/screenshots/filters.png) **My filters**: years of experience, words, companies, places | ![Dark mode](docs/screenshots/today-dark.png) **Dark mode** |

<p align="center"><img src="docs/screenshots/mobile.png" width="260" alt="HireSignal on a phone-sized screen"></p>

<sub>Screenshots use made-up sample jobs and companies.</sub>

## How it works

```mermaid
flowchart LR
  S[Adzuna + Jooble<br/>your roles · Halifax + remote Canada<br/>when you click Search] --> C
  A[Company job boards<br/>Greenhouse · Lever · Ashby] --> C
  B[Job-alert emails<br/>LinkedIn · Indeed · SimplyHired] --> C
  P[Jobs you paste in] --> C
  C[Read full descriptions<br/>clean + de-duplicate] --> D[Fake-job detector]
  D --> E[Decision model<br/>learned from your choices]
  E -->|high score| F[Auto-tailor resume +<br/>cover letter, fact-checked]
  E -->|lower score| M[Other matches]
  F --> R[Needs your review]
  R -->|Approve| G[Form-filler fills the page]
  G -->|you click Submit| T[Confirmation detected:<br/>logged, follow-ups scheduled]
  R -->|Skip + reason| L[(Training data)]
  T --> L
  L --> E
```

## What makes it different

- **It learns what you want.** The decision model starts from your past applications and imported resumes. Every Apply or Skip you click in the dashboard becomes training data, and the model retrains itself after every 3 decisions. Each pick comes with its reasons: the words and factors that pushed it up or down.
- **Positive-unlabeled learning for the cold start.** At first there are only jobs you applied to and no jobs you rejected. 3,000 ordinary postings stand in as lightly weighted "probably not for me" examples. That weight shrinks as your real skips accumulate. Until 10 of your decisions include full job descriptions, the model learns from job titles alone, so it isn't fooled by the difference between title-only history and full postings.
- **A fake-job detector tested honestly.** It's trained on 15,948 real and fake postings (EMSCAD) and tested on companies it never saw in training: ROC-AUC 0.960, PR-AUC 0.787, compared with 0.043 for random guessing. Rules on top catch newer scams, such as Telegram interviews, crypto pay and requests for your SIN.
- **Tailoring that can't lie.** Resumes are built only from facts in your master resume. AI rewording is optional, and every reworded line is fact-checked: it can't add a number, drop a result or name a tool you don't have.
- **One click per application, and only after you approve it.** "Approve and apply" fills every page of the form, answers questions from your saved answers (or writes them with AI from your resume facts only), attaches your tailored resume and cover letter, submits, and logs the application when the employer's confirmation page appears. It stops for anything a person must do: sign-ins and email codes, CAPTCHAs, required questions it can't answer, and terms boxes unless you allow it to accept them. On LinkedIn, Indeed and SimplyHired, which ban automation, it only shows your answers to copy.

## The AI pick score

| Part | Weight | Learned or rule |
| --- | --- | --- |
| How much it looks like jobs you choose | 55% | Learned (logistic regression on TF-IDF features, explainable) |
| Skill match against your master resume | 30% | Computed |
| Your location order: Halifax remote → Halifax hybrid → Halifax on-site → near Halifax → Nova Scotia remote → Nova Scotia on-site → remote from another province (on-site or hybrid outside Nova Scotia is never shown) | 15% | Your rule |
| Roles you're aiming for | +12 points | Your setting |
| Fake-job risk, too many years asked | penalties | Fake-job model + rules |

Jobs above your threshold (default 55) get documents prepared automatically and land in **Needs your review**.

## On a Mac

```bash
bash setup.sh        # once: Python environment and the browser for the form-filler
```

From GitHub:

```bash
git clone https://github.com/PatnSuraj/hiresignal-repo.git HireSignal && cd HireSignal
bash setup.sh
```

Your personal files go in `private/` (git-ignored). On first start HireSignal copies `examples/profile.example.yaml` and
`examples/master_resume.example.yaml` there for you to fill in. The trained fake-job model is included. To retrain it,
download `fake_job_postings.csv` (EMSCAD) from Kaggle, gzip it to `models/fake_job_postings.csv.gz`, and run
`hiresignal train-fraud`.

Then double-click **Start HireSignal.command**. The dashboard opens at http://127.0.0.1:8765 and runs only on your computer.
If `private/` is missing anything (answers, master resume, settings, history), HireSignal copies it from an earlier
HireSignal folder in your home, Downloads, Desktop or Documents, or from `private_start/`. It never overwrites a file.

In **Settings**, add:
- **Adzuna** App ID and App Key (free at developer.adzuna.com)
- **Jooble** API key (free at ca.jooble.org/api/about)
- Optionally your Gmail app password (job-alert emails) and an Anthropic API key (AI rewording)

All keys are stored in the macOS Keychain.

**Teach it with past resumes:** drop your old resumes (PDF or Word) into `private/past_resumes/`, or upload a .zip on the AI model page. They're learned from on the next search.

**How a search works (only when you start it: "Search now", the Search page, ⌘K, or asking the chat):**
1. Adzuna and Jooble are searched for your keywords (or each job title in Settings) in Halifax (40 km), Nova Scotia and remote Canada. Halifax is always searched; other combinations take turns so the free limits last. Company boards and alert emails are read too.
2. For new jobs, the full description is read from the job's own page (it never opens LinkedIn, Indeed, Glassdoor or SimplyHired).
3. Duplicates are removed, every job is checked for scam signs, and the decision model scores it.
4. The best picks get a tailored resume and cover letter and wait in **Ready to apply**.
5. You read the job, the company links and your documents, then click **Approve and apply**. The form opens in a browser, filled in with your answers and documents. You click Submit, HireSignal sees the employer's "thank you" page, logs the application and schedules follow-ups.

SimplyHired, Indeed and LinkedIn don't allow automated logins or applications, so HireSignal never asks for those passwords. Their jobs reach you through Adzuna, Jooble and your alert emails instead. When you apply to one on those sites, the dashboard shows your answers to copy in, and you click **I submitted it**.

## Applying with as little effort as possible

- **Apply to all** (Today page) works through every ready job one after another: open, fill every page, answer questions, attach documents, submit, log.
- **Human verification (CAPTCHA):** HireSignal fills everything first, brings the window to the front, sends a Mac notification and waits up to 15 minutes. You complete the verification yourself, then it submits by itself. It never tries to solve or get around a CAPTCHA. Invisible checks (most Greenhouse forms) need nothing from you.
- **Anything else it can't do** (a sign-in, or a required question with no answer) is listed under **Needs you**, and it moves on to the next job.
- **Autopilot** (off until you switch it on): after each search, while the dashboard is open, it applies on its own to new matches above your score threshold, up to your daily limit.

## Market insights

Every search adds to a small dataset of your own job market. The **Market insights** page turns it into:
- new postings per week
- kinds of roles in demand
- salary ranges by role, against your $75k–$85k target
- who's hiring, and where you've already applied
- which skills employers ask for, and which of them your resume doesn't show yet
- where the jobs are, by your location order
- your own funnel from found to applied to interview

A short "What stands out" summary at the top puts it in plain English.

## The dashboard

| Page | What you do there |
| --- | --- |
| Today | What needs you now: jobs to review, follow-ups due, this week's numbers |
| Needs your review | Read the AI's picks and their tailored files, then Apply or Skip |
| Needs details | Paste descriptions for email leads so they can be scored |
| Other matches | Lower-scoring jobs: prepare documents for any you like |
| Applied | Every application, its files, follow-up date, result and notes |
| Follow-ups | Ready-to-send follow-up emails, marked off when sent |
| Files | All tailored resumes and cover letters (PDF and Word) |
| Add a job | Paste a job you found yourself, or just check it for scam signs |
| AI model | What the model learned, how often it agrees with you, import past resumes |
| My answers | The answers the form-filler types into applications |
| Recruiters | Halifax recruiters and employers hiring tech roles, their public contact details, a pitch email written from your resume, and follow-up reminders |
| Connections | Tests Adzuna, Jooble, Gmail, the AI key and the browser, explains errors such as "403 Forbidden", and shows how much of each free search limit is used |
| Settings → My filters | Years of experience, Senior titles, words, companies, places and boost words |
| **Ask HireSignal** (button on every page) | Chat that answers questions and changes the app for you: "hide jobs that need 8+ years", "never show jobs from X", "only Halifax jobs", "why is search failing?", "undo" |

## The 2.5 dashboard

- **Harbour look:** a dark navy side bar with icons, and the signal-flag logo. A yellow pennant marks the page you're on. Light and dark themes.
- **Quick find (⌘K or /):** jump to any page or saved job, run actions, or type keywords and press Enter to search the job sites.
- **Search jobs page:** keywords, places and age, how many free searches each site has left today, and the results of that search.
- **This week:** weekly application goal, the days you applied, and your streak.
- **Clip to HireSignal:** a bookmarks-bar button. Select a job description on any site, click it, and the Add a job page opens filled in. It only uses what you selected; nothing is read from the site.

## Ask HireSignal

A chat panel that runs the app for you. With an Anthropic key, Claude uses tools to read your saved jobs and change
whitelisted settings. Without a key, a built-in command parser handles the common requests. Every change is
applied to jobs you've already saved: jobs that no longer fit are hidden, and jobs an earlier filter hid come back.
Every change can be undone. It can't submit applications, solve CAPTCHAs, or change anything outside HireSignal.

## Recruiters and direct outreach

Pitching a recruiter or a hiring team directly reaches roles before they're advertised widely, so fewer people
compete for them. HireSignal builds the list from three public sources:
1. staffing agencies in your own Halifax and Nova Scotia search results, with any email or phone printed in the posting
2. Halifax-area employers with recent tech postings
3. a web search (needs an Anthropic key) that keeps only contact details a firm publishes itself, each with the page it came from

It never scrapes LinkedIn or other personal profiles and never sends email for you. "Write my pitch" drafts a
short email from your master resume. Any number or skill the AI adds that isn't on your resume is caught, and the
safe template is used instead.

## Staying inside the free API limits

Jooble's free key allows 100 requests a day. A Canadian key works only on ca.jooble.org; sending it to jooble.org
returns **403 Forbidden**. Adzuna sets per-minute, per-day and per-week limits on each key. HireSignal now:
- searches Halifax every time and rotates your other places and titles
- spaces out its calls
- keeps a daily and weekly budget for each API
- remembers which Jooble site your key belongs to
- pauses an API after a refusal instead of retrying all day
- explains every error in plain words on the Connections page

## Project layout

```
hiresignal/engine.py    pipeline: find → check → score → prepare → track; follow-up reminders
hiresignal/search.py    Adzuna and Jooble searches; full-description reader
hiresignal/schedule.py  removes the old automatic-search job left by earlier versions
hiresignal/prefs.py     decision model (PU learning, explainable scores)
hiresignal/fraud.py     fake-job classifier + rules
hiresignal/jobs.py      job sources, cleaning, de-duplication, location tiers
hiresignal/tailor.py    resume + cover letter tailoring with fact-checking, PDF/Word export
hiresignal/apply.py     form-filler; worker.py runs it in a browser
hiresignal/history.py   learns from your past resumes
hiresignal/limits.py    API budgets and plain-English error messages
hiresignal/health.py    "Check connections"
hiresignal/assistant.py Ask HireSignal (Claude with tools, or built-in commands without a key)
hiresignal/recruiters.py recruiters, employers, pitch emails, outreach tracking
hiresignal/web.py       local dashboard server; static/index.html is the dashboard
```

Personal files (`private/`: answers, master resume, settings, database) and generated documents (`out/`) are never committed.

## Tests

```bash
source .venv/bin/activate && pytest -q   # 30 tests: models, pipeline, Adzuna and Jooble limits, filters, assistant, recruiters, fact-check, form-filler, dashboard API
```

## Limitations

- The fake-job training data is mostly US postings from 2012–2014, which is why the rule layer exists.
- Adzuna and Jooble give a short summary. When the job's own page can't be read (LinkedIn or Indeed links), good matches go to **Needs details** for you to paste the posting.
- Some application systems, Workday especially, use custom widgets. The filler lists those fields as "needs you".

## Privacy

Everything runs on your own computer. Your answers, master resume, settings, application history and the database
live in `private/`, and generated resumes in `out/`; both are git-ignored. API keys are kept in the macOS Keychain,
never in files. The public repository contains only code, example files, the trained fake-job model and test fixtures.

## Credits

- Fake-job model trained on EMSCAD (Employment Scam Aegean Dataset), University of the Aegean, as published on Kaggle as
  "Real / Fake Job Posting Prediction". The raw dataset isn't included; `models/background_postings.json.gz` holds a
  3,000-posting sample used as background for the ranking model.
- Job data from the [Adzuna](https://developer.adzuna.com) and [Jooble](https://jooble.org/api/about) APIs.

## License

MIT. See [LICENSE](LICENSE).


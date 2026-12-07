# FlightSense AI — Project Handoff

> **Instructions for the assistant reading this (ChatGPT):**
> I'm Matthew, one of four people on this team. We present today. Use this document to explain the whole project to me in plain language, one piece at a time, starting with the big picture. Check my understanding with short questions. Then quiz me on the likely Q&A at the end, and on my own slides (8, 12, 13), until I can explain them without notes. Use only the numbers in this document; don't invent statistics. Where the document lists a caveat, make sure I know it.

---

## 1. The one-paragraph version

FlightSense AI estimates, **before a flight departs**, how likely it is to arrive **15 or more minutes late** (the U.S. DOT definition of "late"), and explains **why**. A random-forest model trained on 2024 flight history and weather produces the probability. Then a team of AI "agents", coordinated by Google's Gemini model, gathers evidence (historical delay rates, weather, airport congestion, FAA weather advisories, a knowledge graph) and writes a plain-English explanation. The headline results:
- The model ranks risk clearly better than chance (ROC-AUC 0.66) but is not a crystal ball.
- Weather is the most useful data we added.
- Agent explanations are much better grounded in real evidence than a plain chatbot's (evidence score 4.4–4.7 out of 5 vs 1.7).
- Every answer costs under a cent.

## 2. Team and who presents what

| Person | Role | Slides presented |
|---|---|---|
| Valentina | Data pipeline, knowledge graph (GraphRAG) | 1–4, 9 |
| Stephen | Prediction model | 5–6 |
| Rohan | Agents, orchestrator, demo, evaluation | 7, 10, 11 |
| **Matthew (me)** | **Semantic analysis / RAG over FAA advisories** | **8, 12, 13** (about 1:45 total) |

## 3. The research questions (slide 2)

- **Target:** the flight arrives 15+ minutes late (yes/no). The output is a probability, a risk level (low / moderate / high), the evidence, and an explanation.
- **RQ 1–2:** What predicts delays? How far does flight history alone go, and do weather and airport congestion add to it?
- **RQ 3–4:** Does reading text help? Can semantic analysis of FAA advisories, plus retrieval, make the explanations more useful?
- **RQ 5:** Fixed or dynamic agents? Does letting the orchestrator choose its own agents change quality, speed or cost?

## 4. Data (slide 3)

Four public sources joined into one flight table:

1. **Flights: BTS (Bureau of Transportation Statistics) On-Time Performance.** Every 2024 flight between five big airports: **ATL** (Atlanta), **DFW** (Dallas/Fort Worth), **ORD** (Chicago O'Hare), **DEN** (Denver) and **JFK** (New York). That's **92,780 flights**; another 1,585 cancelled or diverted flights were set aside.
2. **Weather: Open-Meteo historical archive.** Hourly temperature, rain, snow, cloud, wind and gusts. Matched at the origin at departure time and at the destination at arrival time, in local time, with daylight saving handled.
3. **Congestion.** The number of scheduled departures and arrivals per airport per hour, counted from all U.S. domestic flights, not just our five airports. Averages: ATL about 54/hr, JFK about 23/hr.
4. **FAA Center Weather Advisories (CWAs), via the Iowa State Mesonet archive.** **488** advisories for our airports in 2024: thunderstorms, winter weather, turbulence, low visibility. The raw file had 491; 3 were FAA "TEST" messages, which I removed.

**Train/test split by time:** train on January–September (68,667 flights), test on October–December (24,113 flights).
- **Late rate:** 24.3% overall, but only **17.6% in the test months**. The test period was calmer, which matters for interpreting the numbers.

## 5. Keeping the test honest: no "leakage" (slide 4)

Leakage means using information you wouldn't really have before the flight. There are four rules, applied everywhere (the model, the agents, the search and the graph):

1. **Split by time, not at random.** We train on the past and test on the "future".
2. **History comes from the training months only.** Airline, route and airport-hour delay rates are computed from January–September.
3. **No outcome columns as inputs.** Actual times, departure delay and the recorded delay causes are all removed.
4. **An advisory counts only if it was issued before departure.** An FAA advisory is evidence for a flight only if it existed when the flight was scheduled to leave.

## 6. The prediction model (slides 5–6, Stephen)

- **Models compared:** logistic regression, random forest and gradient boosting. The **random forest** using schedule + history + weather won.
- **Test results (Oct–Dec):**
  - **ROC-AUC 0.66.** 0.5 is random. In plain words, it ranks a late flight above an on-time one about 2 times out of 3. By month: Oct 0.64, Nov 0.70, Dec 0.63.
  - **Average precision 0.32**, about 1.8× the 0.18 a random ranking gets.
  - **Precision 40% at a 0.30 cutoff.** Flights it flags are late 40% of the time, 2.3× the average. Recall is 18%: it catches about 1 in 5 late flights.
  - **Accuracy is deliberately not reported.** Always guessing "on time" already scores 82%.
- **Framing:** it's a **risk ranker, not a guarantee**.
- **Feature ablation (slide 6, answers RQ 1–2).** ROC-AUC as each feature group is added:

  | Features | ROC-AUC | Avg precision |
  |---|---|---|
  | Schedule + history | 0.616 | 0.25 |
  | + Congestion | 0.622 | 0.26 |
  | + Weather | 0.661 | 0.32 |
  | All features (incl. advisory flags) | 0.664 | 0.32 |

  - **History alone gets most of the way (RQ 1).** Airline, route and time of day already rank risk above chance.
  - **Weather adds the most (RQ 2):** +0.045 AUC and +0.07 average precision.
  - **Congestion barely helps.**
  - **FAA advisory flags add almost nothing to the model.** They mostly repeat what the weather data already shows. **Their value is in the explanations**, which is the bridge to my part.

## 7. The agent architecture (slide 7, Rohan)

A traveler asks, e.g., *"Will UA 1778, DFW → ORD, be late, and why?"*

- **Orchestrator:** Gemini 3.8 Flash on Google Vertex AI (low "thinking" setting; the team had a $25 budget). It calls specialist agents, then writes one evidence-based answer: probability, risk level, key factors with their sources, recommendation, and explanation.
- **Specialist agents:**
  - **Historical:** delay rates for the airline, route, flight number and departure hour, from training months only.
  - **Weather:** conditions at both airports, plus how flights did historically under similar conditions.
  - **Congestion:** scheduled flights that hour and the percentile for that airport.
  - **Semantic (mine):** FAA advisory search and classification (section 8).
  - **Prediction:** runs Stephen's random forest and returns the probability.
  - **Graph:** queries Valentina's knowledge graph (section 9).
- **Key design choice: Gemini never changes the probability.** The number always comes straight from the model. Gemini only explains it. That keeps the prediction testable and reproducible.
- **Two orchestration modes (RQ 5):**
  - **Fixed:** every agent runs, in a set order, then Gemini writes the answer.
  - **Dynamic:** Gemini decides which agents to call, using function/tool calling.
- **Risk levels:** low under 20%, moderate 20–30%, high 30% and up.
- **Plumbing:**
  - Rohan's code (`flightsense_agents.py`) loads each teammate's tools by name from a shared results folder.
  - Every tool returns the same shape: `{"tool", "status", "records", "notes"}`.
  - My two contract functions are `search_docs(query, k)` and `classify_report(text)`.

## 8. MY PART: semantic analysis / RAG over FAA advisories (slide 8)

**The problem.** FAA advisories are written in dense aviation shorthand. Here is the real one on slide 8 (DFW, Nov 3, 2024, 11:54 CST):

> `AREA SEV TS MOV 22045KT. TOPS ABV FL450 WITH HVY/EXTRM PCPN. POSS SEV. LARGE HAIL. OVR 50 KT SFC GUSTS.`

Plain English: *an area of severe thunderstorms moving at 45 knots, cloud tops above 45,000 ft, heavy to extreme rain, possibly severe, large hail, surface gusts over 50 knots.*

A normal question like "will storms delay my flight?" would never match "SEV TS" in a keyword or TF-IDF search. So the shorthand has to be translated first.

**My code: `rag_tools.py`. It has three stages and makes no LLM calls.**

1. **Shorthand expansion.**
   - About 80 regex rules map FAA abbreviations to plain words. Examples: SEV TS → severe thunderstorm, LIFR → low instrument flight rules, FZRA → freezing rain, EMBD → embedded, MOVG → moving, FRQ → frequent, TB → turbulence, PCPN → precipitation, SFC → surface.
   - The searchable text then contains the words a traveler (or the agent's query) would actually use.

2. **Filtered retrieval (the "R" in RAG).**
   - Each advisory becomes a document: airport, valid time window in local time, hazard tags, severity, plain-English text, and the original text.
   - Search uses **TF-IDF** (term frequency–inverse document frequency, a classic text-similarity method; scikit-learn, word unigrams and bigrams).
   - **Hard filters come before ranking:**
     - **Airport:** only the flight's airports.
     - **Date:** the advisory's valid window must overlap the flight's local day.
     - **Issue time:** the advisory must be issued before departure.
   - Results are ranked by text match plus a severity score. When a date is given, the weighting is 50/50.
   - **Returns nothing when nothing applies.** This is on purpose. Rohan's semantic agent treats any returned advisory as risk-increasing, so returning loosely related advisories on a calm day would mislead the explanation. On a quiet day the tool returns 0 advisories, and the agent can honestly say "no FAA advisories in effect".
   - **Time zones matter.** Advisory times are UTC, flight times are local. ATL and JFK are Eastern, ORD and DFW Central, DEN Mountain. The code converts between them.

3. **Rule-based classifier (`classify_report`).**
   - Pattern rules tag hazards: thunderstorm, hail, strong wind, turbulence, icing/winter, heavy rain, low visibility/ceilings, and more.
   - Each advisory maps to one of **eight disruption categories:**
     - severe weather / thunderstorms
     - winter weather / icing
     - wind and turbulence
     - heavy rain
     - low visibility / ceilings
     - ground stop or traffic program
     - congestion or capacity
     - other
   - It also returns the airports, the time period and a confidence score (capped at 0.95).
   - The Nov 3 DFW advisory is classified as **severe weather – thunderstorms**, with hazards thunderstorm, hail and strong wind, confidence 0.85.

**Why no LLM?** Rules and TF-IDF are **fast, free, deterministic and repeatable**. They can't hallucinate an advisory that doesn't exist. The LLM's job is only to explain the evidence afterwards.

**Why this matters for the results:**
- The advisory flags barely helped the model (slide 6).
- But in the explanations, advisories are concrete, citable evidence. Example: on the Frontier ATL→ORD flight (Nov 11, 101 min late), every agent setup cited the FAA low-visibility advisory active at departure. The plain LLM said early flights are reliable.

**A data-quality finding I made:**
- The dataset's `convective` (thunderstorm) flag was TRUE for only **5** advisories.
- Reading the actual text, my tagger finds **44 thunderstorm advisories out of 488**: ATL 17, DFW 12, ORD 9, DEN 4, JFK 2.
- So the CSV's flag badly undercounts.
- (Known issue: slide 12 in the current deck still says "Only 5 thunderstorm advisories". The correct version is "Few thunderstorm advisories (44 of 488, 12 at DFW): small samples". See section 13.)

## 9. Knowledge graph / GraphRAG (slide 9, Valentina)

- **Built with NetworkX.**
- **Nodes:**

  | Node type | Count |
  |---|---|
  | Airlines | 11 |
  | Routes | 20 |
  | Airports | 5 |
  | Advisories | 488 |
  | Condition types | 5 |

- **Edges:** airline OPERATES route; route DEPARTS/ARRIVES airport; advisory AFFECTS airport; advisory IS_TYPE condition.
- **Delay rates sit on the edges**, from training months only. Advisories link to an airport only if issued before departure.
- **What it's good for: multi-hop questions.**
  - Example question: *"Which American routes touch an airport with an advisory on Nov 3, 2024?"* Answer: 12 routes. The riskiest by history is ORD→ATL at 40% (ATL low visibility).
  - It also tracks how flights did under each advisory type. **DFW departures during thunderstorm advisories: 8 of 8 late**, vs 28% normally. That's a small sample, and the agent says so.
  - Low-visibility advisories show *fewer* delays, because they're mostly early-morning fog, when flights run on time anyway.
- **Honest result:** on single-flight questions the graph was cited in only 1 of 20 answers. Its facts (route rates, advisories) overlap with what the historical and semantic agents already provide. It adds most on multi-hop questions.

## 10. The demo (slide 10, Rohan)

Same route (DFW → ORD), two days, so the difference comes from the conditions on the day.

| | **United 1778 — Sun Nov 3, 2024, 12:29** | **American 328 — Tue Nov 12, 2024, 08:35** |
|---|---|---|
| Model probability | **25.2% → moderate** (1.4× the 17.6% test average) | **10.2% → low** (about half the average) |
| Evidence | Severe thunderstorm advisory at DFW, issued before departure (hail, 50+ kt gusts), found by **my semantic agent**; DFW under thunderstorm advisories 8 of 8 late (graph); United on this route 22% late historically | No FAA advisories at either airport; morning departure, light weather; American on this route 30% late historically |
| What happened | **Arrived 63 min late** | **Arrived 13 min early** |

**Takeaway:** American has the *worse* history on this route, but the model rates it lower because of the weather. 25% isn't a promise of lateness, but the model ranked the right flight about 2.5× riskier.

## 11. Evaluation (slide 11, Rohan; answers RQ 4–5)

- **Test set:** 10 test-month flights (5 late, 5 on time) × 4 setups = 40 answers.
- **Grading:** Stephen and Matthew each gave every answer two scores from 1 to 5, without the setup labels:
  - **correctness:** does the call and reasoning fit what happened?
  - **evidence:** are the claims specific, accurate and sourced?

| Setup | Agents | Time/answer | Cost/answer | Correctness | Evidence |
|---|---|---|---|---|---|
| Single LLM, no data | 0 | 5.2 s | $0.002 | 3.4 | **1.7** |
| Multi-agent + RAG | 5 | 9.8 s | $0.004 | 3.4 | 4.4 |
| Multi-agent + RAG + graph, fixed | 6 | 5.7 s | $0.004 | 3.4 | 4.5 |
| Multi-agent + RAG + graph, dynamic | 6 | 19.0 s | $0.006 | 3.4 | **4.7** |

**How to read it:**
- **Correctness ties at 3.4 by design.** The three agent setups all use the same model probability, so they make the same call. What differs is explanation quality, speed and cost.
- **Evidence is where agents win:** 4.4–4.7 vs 1.7. The plain LLM cites "general knowledge" with no numbers.
- **Dynamic scored highest on evidence but was slowest** (19 s), because it chose to call every agent.
- **Cost is a non-issue:** all 40 answers together cost about $0.17.
- **The graders agreed within one point on 98% of evidence scores.**
- **The plain LLM got 7 of 10 yes/no calls right** at a 0.30 cutoff, by guessing high on 2 late flights. On 10 flights that's noise. All 10 model probabilities were 9–25%, so the model called every flight "on time". Real prediction quality comes from the 24,113-flight test (AUC 0.66), not these 10.
- **Interesting pattern:** the plain LLM spotted holiday travel peaks (the Wednesday before Thanksgiving, the Saturday before Christmas) and called those flights higher. That's a real factor our model doesn't have, so it's a good "next step".
- **Disclosure:** Matthew's half of the grading was done with Claude's help, which the professor allowed. Strictly, that isn't fully "blind" human grading. Be ready to say so if asked about grading method.

## 12. MY SLIDES IN DETAIL

### Slide 8: "Turning FAA shorthand into evidence" (about 0:50)
- **On the slide:**
  - A three-step flow: raw advisory → plain English → classified.
  - The three method cards: shorthand expansion (80+ abbreviations), filtered search (TF-IDF over 488 advisories, filtered by airport and date, ranked by match and severity), and the rule-based classifier (eight categories, no LLM calls).
- **Script:** "FAA advisories are written in dense shorthand, like this real one from Dallas on November 3rd. Our semantic layer does three things. First, it expands over 80 FAA abbreviations into plain English, so 'SEV TS' becomes 'severe thunderstorm'. Second, it searches the 488 advisories, filtered by airport and date and ranked by text match and severity. Third, a rule-based classifier labels each one, here as severe weather with thunderstorms, hail and strong wind. None of this calls the LLM, so it's fast, free and repeatable, and only advisories issued before departure count. Valentina will show how this connects in the graph."

### Slide 12: "What to keep in mind" (limitations and next steps, about 0:30)
- **Limitations:**
  - **Observed weather stands in for a forecast.** We used weather that actually happened as if it were a perfect forecast, a best-case assumption, so real-world accuracy would be somewhat lower. This is the biggest limitation.
  - **Open-Meteo is modeled weather**, not the airport's own station.
  - **Congestion counts domestic flights only**, so JFK (heavy international traffic) is understated.
  - **Thunderstorm advisories are rare:** 44 of 488, 12 at DFW, so samples are small. (The current deck wrongly says "5"; fix it.)
  - **The explanation evaluation is small** (10 flights).
- **Next steps:**
  - Use forecasts saved before departure (NWS, airport TAFs).
  - Add FAA ground stops, ground delay programs and holiday travel peaks.
  - More years and airports, for rare events.
  - A larger blind evaluation.

### Slide 13: "What we learned" (takeaways, about 0:25)
1. **History and weather rank delay risk well above chance:** ROC-AUC 0.66 on unseen months. Weather adds the most; congestion barely helps.
2. **Agents ground explanations in real evidence:** graders scored their evidence 4.4–4.7 out of 5, vs 1.7 for a plain LLM, at under a cent per answer.
3. **Strict pre-departure rules keep the results honest:** the same leakage rules apply to the model, agents, search and graph.

Then: "Thank you, we're happy to take questions."

## 13. Known issues and caveats (know these cold)

- **Slide 12 says "Only 5 thunderstorm advisories".** It's wrong: 5 is the dataset's undercounting `convective` flag, and the text-based count is 44 of 488. The corrected slide is in `FlightSense AI (Matthew edits).pptx`; ask Valentina to apply it to the team copy.
- **Slide 11 footnote says "averaged over two blind graders".** One grader's scores were Claude-assisted. The professor allowed it, but describe it accurately if asked.
- **Weather is observed, not forecast**, so the results are optimistic.
- **The test months were calmer** (17.6% late vs 24.3% for the year).
- **The 10-flight evaluation can't judge accuracy;** it only compares explanations.
- **The rule-based tagger is simple.** Unusual phrasing could be missed, but it's transparent and testable.
- **Only five airports.** A flight touching another airport gets no advisory evidence.

## 14. Likely Q&A (practice these)

- **Why ROC-AUC instead of accuracy?** Only about 18% of test flights were late, so always guessing "on time" scores 82% and is useless. AUC measures ranking.
- **Why doesn't Gemini adjust the probability?** It keeps the prediction testable and reproducible. The LLM explains; the model predicts.
- **How did you prevent leakage?** Time split, history from training months only, no outcome columns, and advisories count only if issued before departure.
- **Why TF-IDF and rules instead of embeddings or an LLM for the advisories?**
  - Once the shorthand is expanded, the vocabulary is small and specific.
  - TF-IDF with hard airport and date filters is accurate enough, instant and free.
  - Rules can't hallucinate.
  - Embeddings or an LLM classifier would be a reasonable next step for richer phrasing.
- **What does "RAG" mean here?** Retrieval-augmented generation: we *retrieve* the relevant advisories (filtered and ranked) and hand them to Gemini as evidence, so the *generated* explanation is grounded in real documents rather than the model's memory.
- **If advisory flags didn't help the model, why bother?** Prediction and explanation are different jobs. The weather numbers already capture the signal for prediction, but a traveler needs a reason they can verify, like "the FAA issued a severe thunderstorm advisory at DFW before you left". Agent evidence scores went from 1.7 to 4.4–4.7.
- **Why did the plain LLM get 7/10 right?** Noise on 10 flights. It guessed high on 2 late flights with no evidence. The model's real performance comes from 24,113 test flights.
- **Fixed vs dynamic: which is better?** Dynamic scored slightly higher on evidence (4.7 vs 4.5) but took 19 s vs 5.7 s. For a real product, fixed is the better tradeoff.
- **What was the cost?** About $0.17 for all 40 evaluation answers, under a cent each.
- **Why are low-visibility advisories linked to fewer delays?** They're mostly early-morning fog, and early flights run on time anyway (time of day confounds it).
- **What would you do next?** Real pre-departure forecasts, FAA ground stops and delay programs, holiday calendars, more years and airports, and a larger blind evaluation.

## 15. Glossary

| Term | Meaning |
|---|---|
| **BTS** | Bureau of Transportation Statistics, the source of on-time flight data |
| **CWA** | Center Weather Advisory: a short-term FAA weather warning for an area |
| **TAF / NWS** | Terminal Aerodrome Forecast (airport forecast) / National Weather Service |
| **ROC-AUC** | Probability the model ranks a random late flight above a random on-time one; 0.5 = random, 1.0 = perfect |
| **Average precision** | Area under the precision–recall curve; better for rare positives; baseline equals the late rate (about 0.18) |
| **Precision / recall** | Of flagged flights, how many were late / of late flights, how many were flagged |
| **Random forest** | Many decision trees voting; handles mixed features well |
| **Ablation** | Adding or removing feature groups to see what each contributes |
| **Leakage** | Accidentally using information not available at prediction time |
| **TF-IDF** | Text-similarity scoring that weights words that are frequent in a document but rare overall |
| **RAG** | Retrieval-augmented generation: retrieve documents, then have the LLM answer from them |
| **GraphRAG** | RAG where the retrieved context comes from a knowledge graph |
| **Orchestrator** | The LLM that decides which agents or tools to call and writes the final answer |
| **Tool / function calling** | The LLM requests a specific function run with arguments; how "dynamic" mode chooses agents |
| **LIFR / IFR** | Low / instrument flight rules: very low clouds or visibility |
| **kt / FL450** | Knots / flight level 450 = 45,000 ft |

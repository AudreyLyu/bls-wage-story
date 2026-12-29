"""
The narrative layer: every headline, subtitle and written insight in one place, so the Dash
app and the LaTeX report tell exactly the same story.

Headlines are claims (what the chart shows), subtitles say what is plotted and in which units,
insights explain what the chart reveals and why it matters. Numbers quoted here were computed
from data/processed (see notebooks 03-04); they describe each chart's DEFAULT view, and each
chart also prints a live "reading" line for whatever the user selects.
"""
from __future__ import annotations

TITLE = "Behind the Average"
SUBTITLE = "How sector, place and position shape American pay"
BYLINE = "Audrey Lyu · 2026"

THESIS = (
    "Headlines report *the* average wage. But every average is a choice about who gets a vote, each "
    "county or each worker, and it hides who earns what and where. This story "
    "follows five sectors through the BLS data at three scales, **time, place and position**, "
    "and finds at each scale that the average describes almost no one."
)

FOCUS_NOTE = (
    "**Industry Spotlight lens.** Five focus sectors carry the story, each with a fixed color: "
    "**Tech** (NAICS 51), **Finance** (52), **Mining, Oil & Gas** (21), **Manufacturing** (31–33) "
    "and **Hospitality & Food** (72). The other 14 private sectors appear in gray for context."
)

RESEARCH_QUESTIONS = [
    ("RQ1", "Time",
     "Did paychecks keep pace with prices through the 2020 shock and the 2021–23 inflation surge, "
     "and *whose* paychecks did?", "CPI, CES hourly earnings, JOLTS"),
    ("RQ2", "Place",
     "How far apart are the *typical county* and the *typical worker* in each sector, and what does "
     "the gap reveal about where high-wage jobs concentrate?", "QCEW county wages"),
    ("RQ3", "Position",
     "Inside a single occupation, how wide is the ladder from entry-level (10th percentile) to "
     "senior (90th) pay?", "OEWS national"),
    ("RQ4", "Position × Place",
     "Do metros where an occupation clusters pay that occupation more than the national median?",
     "OEWS metro + national"),
    ("RQ5", "Prediction",
     "How well do a county's structural features (sector, workplace size, scale, state) predict its wage?",
     "QCEW + machine learning"),
]

HERO_STATS = [
    ("+174%", "Tech's typical worker vs its typical county",
     "$3,394 vs $1,238 a week: the largest gap of any sector"),
    ("7 counties", "pay half of the tech payroll BLS publishes by county",
     "it takes 69 counties to reach half of all-industry payroll"),
    ("+9.5% vs −1.2%", "Real pay growth, 2019→2025",
     "lowest-paid CES supersector (Leisure & Hospitality) vs highest-paid (Information)"),
    ("+5% in 2 months", "Average hourly pay, Feb→Apr 2020",
     "while 22 million jobs disappeared: a composition effect, not raises"),
]

ACTS = {
    "time": dict(
        number="Act 1", title="Time: the average that rose when jobs vanished",
        lede=("Monthly BLS series, 2015–2025. Over seven years, wages outran overall prices, and the "
              "biggest real gains went to the *lowest*-paid workers. But the national average also "
              "produced one of the decade's most misleading numbers.")),
    "place": dict(
        number="Act 2", title="Place: the typical county vs the typical worker",
        lede=("County wages for 2024, all 19 private sectors. The same data, summarized two "
              "honest ways, ranks the sectors differently: give each county one vote, or each worker one vote.")),
    "model": dict(
        number="Act 4", title="Prediction: what does a county's structure tell us about its wages?",
        lede=("If the averages hide so much, how much can we recover from structure alone, meaning sector, place, "
              "workplace size and local scale? We train three models on 2,503 counties, test them on 626 counties "
              "they have never seen, and let you query the winner.")),
    "position": dict(
        number="Act 3", title="Position: the ladder inside a job",
        lede=("Occupational wage percentiles, May 2024. Even inside a single job title, pay spans a wide "
              "range, and whether a metro pays more where a job clusters depends on the kind of job.")),
}

S_TS = "CPI-U, CES and CPS (seasonally adjusted), Jan 2015–Dec 2025"
S_JOLTS = "JOLTS, total nonfarm, seasonally adjusted"
S_QCEW = "QCEW 2024 annual averages, private ownership, 50 states + DC"
S_OEWS = "OEWS May 2024, cross-industry, detailed occupations"

CHARTS: dict[str, dict] = {
    # ------------------------------------------------------------------ Act 1
    "A1": dict(
        type="Indexed multi-series line", rq="RQ1",
        headline="Since 2019, paychecks outran prices overall, but only just kept pace with rent and groceries",
        subtitle="Average hourly earnings (all private employees) vs the Consumer Price Index, each rebased to "
                 "100 at the start of the selected window. Choose a price category and drag the window.",
        insight=(
            "From January 2019 to December 2025, average hourly pay rose **34%** while overall prices "
            "rose **29%**. Measured against what households feel most, the margin disappears: shelter "
            "(+35%), food (+34%) and energy (+40%) rose as fast as pay or faster. Between those dates, "
            "the 2021–23 surge (CPI peaked at **9.0%** a year in June 2022) erased the early pandemic "
            "real gains: by mid-2022 the real average wage was back at its January 2019 level. Holding the job "
            "mix fixed (the Employment Cost Index for private wages and salaries), pay rose **30.6%** from December "
            "2018 to December 2025 against 29.0% for prices: it kept up, but only just.\n\n"
            "Watch the **April 2020 spike**. Average pay jumped 5% in two months, at the same moment "
            "22 million jobs disappeared. Nobody got a raise: the lowest-paid workers lost their jobs, "
            "which pushed the average of the remaining workers up. That is the first average in this "
            "story that describes no one."),
        source=S_TS + ". October 2025 CPI was not collected (2025 lapse in appropriations).",
    ),
    "A2": dict(
        type="Ranked horizontal bar", rq="RQ1",
        headline="The lowest-paid sector gained the most real pay; the highest-paid lost ground",
        subtitle="% change in real (CPI-deflated) average hourly earnings between two annual averages, in "
                 "January-2019 dollars. Pick the two years to compare.",
        insight=(
            "Between 2019 and 2025, real hourly pay in **Leisure & Hospitality** (the CES supersector that "
            "contains Hospitality & Food) rose **9.5%** and "
            "**nonsupervisory** workers (the lower-paid ~80% of private payrolls) gained 5.8%, while "
            "**Information** (which contains Tech) slipped 1.2% and **Mining & Logging** fell 5.1%. The tight 2021–22 labor market "
            "raised pay fastest at the bottom (see the quits charts below): workers in low-wage jobs "
            "could quit for better offers, and employers had to bid for them.\n\n"
            "Real pay in this chart is CPI-deflated, so the 2025 average excludes October 2025, the month "
            "CPI was not collected. The table view shows how many months each average uses."),
        source=S_TS + ". Sector series are CES supersectors (Information; Financial Activities; Mining & "
                      "Logging; Manufacturing; Leisure & Hospitality).",
    ),
    "A6": dict(
        type="Animated bar race", rq="RQ1",
        headline="Month by month, the lowest-paid sector pulled ahead in the real-pay race and stayed there",
        subtitle="Cumulative % change in real (CPI-deflated) average hourly earnings since January 2019, one frame "
                 "per month. The race plays when it scrolls into view; press Play to replay or drag the slider.",
        insight=(
            "**Leisure & Hospitality** has led every month since **July 2021** and ends December 2025 **10.6%** "
            "ahead of its January-2019 real pay. The race also shows *when* the gap opened: at the June-2022 "
            "inflation peak, real pay was **4.5% below** its January-2019 level in Information and **6.2% below** "
            "in Mining & Logging, while Leisure & Hospitality was still **5.6% above**. Watch April 2020 too: every bar jumps "
            "at once, the composition effect from the chart above, before falling back.\n\n"
            "The static ranking (previous chart) compares annual averages; this view compares single months, so "
            "end values differ slightly (10.6% here vs 9.5% for 2019→2025 annual averages). October 2025 has no "
            "CPI, so it has no frame."),
        source=S_TS + ". Sector series are CES supersectors; deflated by CPI-U all items.",
    ),
    "A3": dict(
        type="Calendar heatmap", rq="RQ1",
        headline="Shocks show up as a single dark row, and the 2025 shutdown as a missing cell",
        subtitle="Year × month grid (months in calendar order). Switch the metric: unemployment rate, "
                 "monthly CPI inflation (diverging: blue = falling prices), or quits per layoff.",
        insight=(
            "Read across a row for one year and down a column for one month. Unemployment shows no seasonal "
            "pattern (the series is seasonally adjusted) but one unmistakable shock: **14.8%** in April 2020, "
            "fading over two years to a low of **3.4%** (April 2023). Switch to monthly inflation and 2021–22 "
            "turns red; switch to quits per layoff and the same years light up as the Great Resignation "
            "(2.9 quits per layoff on average in 2022, vs 1.8 before the pandemic).\n\n"
            "The **n/a cells are deliberate.** October 2025 was never collected, and November's monthly "
            "change needs October as its base. We leave both blank rather than invent a value: a filled "
            "cell would show 0% inflation for October and double-count two months in November."),
        source=S_TS + "; quits per layoff from JOLTS.",
    ),
    "A4": dict(
        type="Small multiples (faceted lines)", rq="RQ1",
        headline="2020 was a layoff shock; 2021–22 was a quitting wave; by 2025 churn fell below pre-pandemic levels",
        subtitle="JOLTS turnover, monthly. Each panel has its own y-axis because the series differ in scale. "
                 "Gray bands: the 2020 shock and the 2021–23 surge. Toggle levels vs year-over-year change.",
        insight=(
            "Layoffs spiked to **13.0 million** in March 2020 and fell back within weeks; hires peaked in "
            "May 2020 as businesses reopened. Then the pattern reversed: **job openings hit 12.3 million** "
            "(March 2022) and **quits hit 4.5 million** a month (April 2022), when workers had the most "
            "leverage of the decade. By late 2025, openings (6.6 million) and quits were below their "
            "2019 levels.\n\n"
            "Separate panels with independent axes are the honest way to compare these series. On one "
            "shared axis, the March 2020 layoff spike would flatten every other line."),
        source=S_JOLTS + ".",
    ),
    "A5": dict(
        type="Grouped bar", rq="RQ1",
        headline="In 2022 Americans quit 50.6 million jobs, the most in the decade",
        subtitle="Annual totals of JOLTS hires, quits and layoffs & discharges (millions). Choose which flow to highlight.",
        insight=(
            "Quits are workers' bargaining power in one number: people quit when they expect a better job. "
            "Annual quits rose from 33.6 million (2015) to **50.6 million (2022)**, then fell back to 38.0 "
            "million in 2025. **2020 is the only year in which layoffs exceeded quits.**\n\n"
            "This is the mechanism behind the bar chart above: the quitting wave of 2021–22 is when low-wage "
            "sectors raised pay fastest."),
        source=S_JOLTS + ". Annual total = sum of 12 monthly values.",
    ),
    # ------------------------------------------------------------------ Act 2
    "P1": dict(
        type="Choropleth map", rq="RQ2",
        headline="Where each sector's high-paying counties are",
        subtitle="Average weekly wage by county, 2024 (log color scale). Gray counties: no published data "
                 "(BLS suppresses cells that could identify an employer). Use the sector and state filters above.",
        insight=(
            "Switch sectors to watch the geography change. **Tech's** darkest counties are the Bay Area "
            "(San Mateo, Santa Clara, San Francisco) and Seattle (King County), plus a few tiny "
            "data-center counties such as Crook County, OR. **Mining** reverses the urban pattern: oil-field "
            "counties such as Midland, TX and Williams, ND rank in the top 10% of mining counties and pay "
            "about 1.5× their own local all-industry wage, far from any big city. **Hospitality & Food** is "
            "light almost everywhere except resort "
            "and big-city counties.\n\n"
            "A map gives every county equal area on the screen, which matches the *typical-county* view. "
            "The charts below show what that view leaves out."),
        source=S_QCEW + ". Boundaries: Census 2024 cartographic files (Connecticut planning regions).",
    ),
    "P2": dict(
        type="Violin + box plot with weighted marker", rq="RQ2",
        headline="Tech's typical worker earns more than almost every county pays its tech workers",
        subtitle="Distribution of county average weekly wages per sector (each county = one observation, log scale). "
                 "Box: middle 50% of counties, line = median county. ◆ = employment-weighted average (the typical worker).",
        insight=(
            "This chart holds the central comparison. The violin and box show the **typical county**: half of "
            "counties pay tech workers less than $1,238 a week. The diamond shows the **typical worker**, "
            "$3,394, which sits above the box and nearly all of the violin: only **38 of 2,279 counties** "
            "(the outlier dots in the upper tail) pay that much. A handful of very large, very high-paying "
            "counties employ so many tech workers that they *are* the average.\n\n"
            "For Manufacturing, the diamond ($1,631) sits just above the box. Factories are spread "
            "across thousands of counties that pay similar wages, so the two views roughly agree."),
        source=S_QCEW + ". Weighted average = Σ total annual wages ÷ (52 × Σ employment).",
    ),
    "P3": dict(
        type="Dumbbell", rq="RQ2",
        headline="Tech ranks 7th by county, but 1st by worker",
        subtitle="For every private sector: ○ typical county (unweighted median of county wages) and ● typical "
                 "worker (employment-weighted average). Re-sort to watch the ranking change.",
        insight=(
            "Sort by the typical county's pay and Tech lands **7th**, behind Utilities, Management, Mining, "
            "Professional Services, Wholesale and Finance. Sort by the typical worker and it is **1st**. "
            "**Finance** (+111%) and **Arts & Recreation** (+111%) show the next largest gaps. In Arts, large "
            "entertainment counties such as Los Angeles and Manhattan pay $2,000–2,500 a week, while the typical "
            "county's arts jobs (golf courses, gyms, fairs) pay $455; the gap stays +98% even without Los Angeles. **Agriculture** shows "
            "almost no gap (+0.4%).\n\n"
            "**Mining** shows the opposite: it is the **3rd**-best-paying sector by county, ahead of Tech "
            "and Finance, because oil-field work pays well in rural counties too, but only 5th by worker. "
            "Headquarters add to its gap (+63%): Harris County (Houston) alone employs 63,000 mining "
            "workers at $4,573 a week, and without it the gap would be +44%. The large gaps sit in sectors whose highest-paid workers cluster in a few large counties."),
        source=S_QCEW + ".",
    ),
    "P4": dict(
        type="Concentration curve (Lorenz-style)", rq="RQ2",
        headline="Half of the tech payroll BLS publishes by county is paid in just 7 counties",
        subtitle="Cumulative share of each sector's payroll paid by its top-N counties (counties ranked by payroll, "
                 "log scale). The gray curve, all industries combined, is the baseline. The number after each "
                 "legend entry (and the dot on each curve) is how many counties it takes to reach half.",
        insight=(
            "It takes **69 counties** to account for half of all-industry payroll, which roughly follows "
            "where people live. Tech needs only **7** (Santa Clara alone pays 10% of the disclosed total), Mining 15 (Harris "
            "County, TX pays 23%) and Finance 26 (Manhattan pays 16%). Hospitality & Food (75) follows the "
            "baseline almost exactly, because restaurants go where people are, and Manufacturing (115) is "
            "*more* evenly spread than the population.\n\n"
            "This measures the concentration that the violin's diamond implies. The steeper a sector's "
            "curve, the larger its gap between the typical county and the typical worker."),
        source=S_QCEW + ". Suppressed counties are not in the file, so these shares describe disclosed payroll.",
    ),
    "P5": dict(
        type="Histogram with marginal box", rq="RQ2",
        headline="How one state's counties compare with the rest of the country",
        subtitle="Share of counties in each weekly-wage bin (log scale) for the selected sector: the selected "
                 "state (bars) vs all other U.S. counties (line). Boxes above: medians and middle 50%.",
        insight=(
            "The default view, **Michigan tech**, sits slightly *left* of the nation: the median Michigan "
            "county pays its tech workers $1,150 a week, vs $1,241 elsewhere. Yet Michigan's typical tech "
            "*worker* earns far more (+58% in the scatter above), because most of them work in Oakland County "
            "(13,000 workers at $2,174 a week) and Washtenaw County, home of Ann Arbor ($2,635). A histogram "
            "of counties shows places; it cannot show where the people are.\n\n"
            "Shares of counties, not counts, make a state with 70 counties comparable with 2,200 others. "
            "Switch the sector to **Manufacturing**: Michigan moves to the right of the nation (median $1,258 "
            "vs $1,211) and loses the low-wage tail that rural manufacturing has elsewhere."),
        source=S_QCEW + ".",
    ),
    "P6": dict(
        type="Scatter with y = x reference", rq="RQ2",
        headline="The gap is a big-state, big-city phenomenon: Washington's tech workers earn 4× its typical county's tech wage",
        subtitle="Each bubble is a state (size = sector employment). x = typical county, y = typical worker; points "
                 "above the diagonal have a positive gap. The selected state is circled.",
        insight=(
            "For Tech, the gap is largest where one metro dominates a big state: **Washington +305%** (King "
            "County), **California +277%**, **New York +175%**, **Illinois +152%**. Michigan's gap is +58%. "
            "Five small states sit at or slightly below the line (Hawaii −16%, Rhode Island −9%), where the "
            "biggest county is not the best-paying.\n\n"
            "This is the state-level answer to *why* the national gap exists: a few large counties inside "
            "a few large states pay far above everyone else and employ most of the sector's workers."),
        source=S_QCEW + ".",
    ),
    # ------------------------------------------------------------------ Act 3
    "O1": dict(
        type="Range plot (10th–90th percentile)", rq="RQ3",
        headline="Inside a single job title, the 90th-percentile worker often earns 2–3× the 10th",
        subtitle="Annual wage percentiles by occupation, May 2024. Thin line: 10th–90th percentile; bar: 25th–75th; "
                 "○ median. ▶ = 90th percentile at or above $239,200, which BLS does not publish (top-coded).",
        insight=(
            "Across all 826 occupations with published annual wages, the median 90/10 ratio is **2.3×**. Knowledge "
            "families have the longest ladders: Computer & Mathematical and Business & Financial "
            "occupations both have a median ratio of **2.8×**, compared with 1.9× for Production and Food "
            "Preparation, where pay is flatter. Extremes run from 1.3× (Postmasters) to 7.1× (theatrical makeup artists).\n\n"
            "The ▶ markers show BLS's **top-coding**: 45 occupations' 90th percentile is at or above "
            "$239,200 and not published. We draw these at the ceiling with an open arrow and treat their "
            "ratio as a lower bound. Imputing a value would understate the top-heavy pay this chart is about."),
        source=S_OEWS + ". Hourly-only occupations (e.g. actors) have no annual wage and are excluded.",
    ),
    "O2": dict(
        type="Bubble chart (log x)", rq="RQ4",
        headline="Clustering pays for software developers, but not for most jobs",
        subtitle="Each bubble is a metro area (size = employment in the occupation; only metros above the employment "
                 "floor). x: location quotient (how concentrated the job is locally, log scale); y: metro median pay "
                 "vs the U.S. median for the same occupation. Michigan metros are circled.",
        insight=(
            "For **Software Developers**, concentration and pay rise together (r = **0.53**): each doubling "
            "of the location quotient goes with about **+8 points** of pay premium, from Lansing (−31%) to "
            "San Jose (+56%, where developers are 7× as concentrated as nationally). Accountants show a "
            "weaker version (r = 0.32).\n\n"
            "**This is not the general rule.** Across 255 occupations found in at least 20 metros, the median "
            "correlation is **−0.09**, and only 39% are positive. Registered nurses (−0.23) and construction "
            "laborers (−0.36) are more concentrated in metros that pay them *less*. The clustering "
            "premium is a knowledge-economy effect, which is why the knowledge sectors also have the largest "
            "county-vs-worker gaps in Act 2."),
        source="OEWS May 2024 metro and national files (Metro Pay Premium joined on occ_code). "
               "The employment floor removes small-sample location quotients.",
    ),
    # ------------------------------------------------------------------ Act 4
    "M1": dict(
        type="Model comparison (bars + CV error bars)", rq="RQ5",
        headline="Gradient boosting beats every alternative on counties it has never seen",
        subtitle="Held-out test metrics for three tuned models and two naive baselines (bars). For RMSE, the diamonds "
                 "show the grouped 5-fold cross-validation estimate (± one SD across folds). Switch the metric.",
        insight=(
            "**Gradient boosting** predicts a held-out county's sector wage with **R² = 0.78** on the log scale, a "
            "typical miss of **$187 a week** (median error 11%), and **72%** of predictions within ±20%. It cuts "
            "RMSE by **17%** and dollar error by **20%** compared with the strongest naive rule (\"use the median wage of "
            "this sector in this state\"), which already captures most of what a lookup table can.\n\n"
            "Two checks make the result trustworthy. The CV estimate (0.231) and the test score (0.235) agree, so the "
            "ranking does not depend on one lucky split. And the **one-standard-error rule** asked whether a "
            "simpler model was statistically tied with the best; none was (random forest 0.242, ridge 0.250 vs "
            "a threshold of 0.236), so the extra complexity is warranted."),
        source="QCEW 2024 annual averages; 32,224 training rows (2,503 counties) / 7,967 test rows (626 counties).",
    ),
    "M2": dict(
        type="Predicted vs actual (log–log scatter)", rq="RQ5",
        headline="Most predictions fall within ±20%; the large misses are tiny workplaces",
        subtitle="Each point is a county-sector in a held-out county. Diagonal = perfect prediction; the gray lines "
                 "mark ±20%. Focus sectors in color. Choose a model or a single sector.",
        insight=(
            "Points hug the diagonal across a 30-fold range of wages, from $200 to $6,000 a week. The misses are not "
            "random: the median error is **22% for county-sectors with fewer than 50 workers but 8% above 5,000**. "
            "The largest misses are cells like Lincoln County, OK's 'management of companies' ($411 actual vs "
            "$1,606 predicted). A small cell is one or two employers, whose pay depends on what *those* firms do, "
            "which no county-level feature can know. This is the same small-cell noise flagged in cleaning step S8a.\n\n"
            "Switch the model to the sector × state baseline to see the cloud widen: the baseline cannot tell a big-city "
            "county from a rural one in the same state."),
        source="QCEW 2024 annual averages; predictions on held-out counties only.",
    ),
    "M3": dict(
        type="Permutation importance (bars)", rq="RQ5",
        headline="Sector is by far the strongest predictor; state and local scale refine it",
        subtitle="How much the held-out RMSE rises when one feature is randomly shuffled (10 repeats, ± SD). Log scale: "
                 "sector is about 15× the next feature.",
        insight=(
            "Shuffling the **sector** raises error by 0.42 log points, which is what you would expect from Act 2: the gap "
            "between Hospitality ($412) and Utilities ($2,118) dwarfs everything else. **State** comes second (cost of living, "
            "state labor markets), followed by the county's scale: sector employment, its share of local jobs, county "
            "size and job density. **Workplace size** (workers per establishment) matters least.\n\n"
            "Read the smaller bars with care. County size, density and sector employment are correlated, so shuffling "
            "one of them leaves the others to stand in, and each one's importance is understated."),
        source="Permutation importance of the selected model on the 626 held-out counties.",
    ),
    "M4": dict(
        type="Error distribution by sector (box plots)", rq="RQ5",
        headline="Structure predicts pay where it follows population, and misses where pay concentrates",
        subtitle="Distribution of % prediction errors on held-out counties, by sector (box = middle 50%, line = median, "
                 "whiskers = 10th–90th percentile). "
                 "Sorted from hardest to easiest to predict.",
        insight=(
            "The hardest sectors to predict are **Tech** (median error 19%), **Arts & Recreation** (19%), "
            "**Management of Companies** (17%) and **Mining** (16%), the same sectors with the largest "
            "typical-county vs typical-worker gaps in Act 2. Their pay depends on *which* employer is in town (a data "
            "center, a headquarters, an oil field), not on the county's size or state.\n\n"
            "The easiest are **Retail** (6%), **Hospitality & Food** (7.5%), **Construction** (8%) and **Healthcare** (9%): "
            "sectors that exist wherever people live and pay roughly what the local labor market pays. Each box is "
            "centered close to zero, so the model is not systematically biased for any sector; it is only less "
            "certain for some, which is why the prediction tool's interval is wider for Tech than for Retail."),
        source="QCEW 2024 annual averages; held-out counties.",
    ),
}

# End-of-page bridges: each act ends by naming the question the next act answers.
BRIDGES = {
    "data": ("/conclusions", "Conclusions",
             "**That is the evidence trail:** every number in the story comes from these cleaned files. "
             "What does it all add up to?"),
    "time": ("/place", "Act 2 · Place",
             "**So far:** the national average rose when low-paid jobs vanished, and it hid who gained afterwards. "
             "But an average over *places* can mislead too: does a sector's typical county pay what its typical worker earns?"),
    "place": ("/position", "Act 3 · Position",
              "**So far:** high-paying jobs cluster in a handful of counties, so the typical worker and the typical county "
              "can be 2.7× apart. But a county wage is itself an average. Inside one job title, how far apart is the pay?"),
    "position": ("/model", "Act 4 · Prediction",
                 "**So far:** pay ladders are longest in knowledge jobs, and clustering pays only there. If averages hide "
                 "this much, how much can a county's *structure* alone predict about its wages?"),
    "model": ("/conclusions", "Conclusions",
              "**So far:** structure predicts pay well where it follows population and poorly where it concentrates, "
              "the same pattern every act found. What does it add up to?"),
}

CONCLUSIONS = [
    ("Time", "Over 2019–2025, wages outran overall prices by about 5 points, but only matched shelter and "
             "food. The lowest-paid workers gained most, helped by the 2021–22 quitting wave, while Information and "
             "Mining & Logging lost real ground. The April 2020 'pay spike' was a composition effect."),
    ("Place", "Who pays most depends on whom you count. Tech's typical worker earns 2.7× its typical "
              "county's wage, because 7 counties pay half its county-level payroll. Manufacturing's two views nearly agree. "
              "Our county-built averages match BLS's official national figures within −5.7% to +3.5%, and the "
              "difference is explained by unknown-county and suppressed cells."),
    ("Position", "Within one occupation, top earners make 2–3× the bottom, with the longest ladders in tech "
                 "and finance. The 'clustering premium' holds for knowledge jobs (software developers r = 0.53) "
                 "but not for most occupations (median r = −0.09)."),
    ("Prediction", "Structure alone (sector, state, workplace size, local scale) predicts an unseen county's sector "
                   "wage with R² = 0.78 and a median error of 11%. Gradient boosting beat ridge, random forest and naive "
                   "baselines under county-grouped validation. It predicts well where pay follows population (Retail 6% "
                   "error) and worst where pay concentrates (Tech 19%)."),
]

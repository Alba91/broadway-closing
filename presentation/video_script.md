# Video script (about 13–15 minutes)

**Format.** About ten slides with the paper's figures, plus one short screen recording of the repository. Record with Zoom, OBS or QuickTime, at least 720p. Put the file in this folder as `presentation.mp4`, or a working link in the README if it is too large for GitHub (Requirement 4.2d). Don't run the full pipeline live (it takes about ten minutes): show it once, briefly.

**Slides at a glance**

| # | Slide | What it shows |
|---|---|---|
| 1 | Title | Title, name, course |
| 2 | The question | The producer's dilemma, the four questions |
| 3 | Data | Source, titles → runs, the sample (Table 1) |
| 4 | Method | Features, train before 2010 / test after, AUC |
| 5 | Q1: Can closing be predicted? | Table of all classifiers |
| 6 | Q1: Where it fails | The limited engagements |
| 7 | Q2: Level or shape? | Cluster figure (Figure 1) + the four tests |
| 8 | Q3: How long? | Gaussian process intervals (Figure 2) |
| 9 | Q4: What should a producer do? | Decision curve (Figure 3), dollars |
| 10 | Q4: The option to abandon | Q-learning table and policy (Figure 4) |
| — | Screen recording | The repo, `run_all.sh`, one notebook |
| 11 | Conclusion | The four answers, limitation, AI use |

Timings assume about 130 words per minute. The text below is a base: say it in your own words.

---

## 1. The question (1 min) — slides 1–2

Hello, my name is Alexandre Levenishti, and this is my semester project for Advanced Data Analytics.

A Broadway production is an investment. Producers pay the theatre, the cast and the crew every week, and only get their money back if the show runs long enough. Most never get there: in my data, seven runs out of ten close within six months. So the decision that matters comes early. After a month, the producer knows how many seats he sold, at what price, in what theatre, and he has to choose: keep paying, or close?

My question is whether those first four weeks predict that a show closes within six months. I answer it in four steps, each raised by the previous one: can closing be predicted? What carries the signal? How long will a run last? And what should a producer do with all this?

I've worked as a stagehand at the Opéra de Lausanne since 2018, so this question is close to my world.

## 2. Data (1 min 30) — slide 3

The data are the weekly grosses of every Broadway production from 1985 to 2020, published by Playbill from the Broadway League's figures and released by the TidyTuesday project: 47,524 show-weeks. Each week gives the gross, prices, seats sold, capacity, performances and previews, and a CPI series puts everything in 2020 dollars.

The key cleaning step: a title is not a run. A Streetcar Named Desire came to Broadway four separate times between 1988 and 2012, with different productions. Same story, but each production has its own start and its own end. So when a title disappears for more than eight weeks, its return counts as a new run; a holiday break stays in the same run.

Then I keep only runs whose outcome I can see. I drop the shows already playing in 1985, because I never see their first month, and the ones that opened too close to the end of the data, because I can't tell whether they closed within six months. That leaves 1,147 runs, 71% of which close within six months.

## 3. Method (1 min) — slide 4

From the first four weeks I build eleven features: capacity, its change, real gross, real price, theatre size, preview weeks, whether it's a revival, the opening year and a few more.

I train on runs that opened before 2010 and test once on the 370 runs from 2010 to 2019, because a producer in 2012 can't learn from 2015. The 2010 cut leaves about two thirds of the runs for training and a full decade for testing, and was fixed before looking at results.

Because 71% of shows close, accuracy is misleading: a model that always says "closes" is already 71% right. So I use the AUC. Take one show that closed and one that survived: the AUC is the share of such pairs where the model gives the higher risk to the one that closed. 0.5 is a coin flip, 1 is perfect.

## 4. Q1: Can closing be predicted? (2 min) — slides 5–6

Yes. The logistic regression ranks the test shows with an AUC of 0.81, so about eight pairs out of ten in the right order.

I then tried the other classifiers from the course: a random forest, a neural network and k-nearest neighbours. They all land at about 0.80 to 0.81. That's a result in itself: the limit is the data, not the model. If there were complex non-linear patterns, the flexible models would have pulled ahead. They didn't, so the simple model is enough.

Is it luck? I repeated everything with cuts in 2005, 2008, 2010 and 2012: the AUC stays between 0.75 and 0.81. 2010 is at the top of that range, so the honest claim is 0.75 to 0.81. And without the opening year the AUC doesn't move, so it isn't a calendar trend.

What does the model look at? The level: weekly gross, theatre size, share of seats sold, ticket price. A show that fills a big house at high prices tends to stay. A small decision tree turns this into a rule: a show grossing over 374,000 dollars a week, in a theatre over 1,030 seats, with at least two weeks of previews, closes early only 39% of the time, against 69 to 100% for every other group.

Where does it fail? Hugh Jackman, Back on Broadway, Lucky Guy with Tom Hanks, The Audience with Helen Mirren. They sold out and still closed early, because they were limited engagements: a star books ten weeks, plays ten weeks and leaves. Closing was the plan, not a failure, and nothing in my data says a show was booked for a fixed run. That's the main limitation of the project.

## 5. Q2: What carries the signal, level or shape? (2 min 30) — slide 7

Everything the model uses measures a level. So the next question: does the shape of the start add anything? Take two shows both averaging 70% full over the month: one goes 60, 65, 75, 80, the other 80, 75, 65, 60. Same average, opposite direction. Does the direction matter once you know the average? I tested it four ways.

First, clustering. K-means finds three types of start: strong, building and weak, closing 62, 69 and 88% of the time. But adding them to the model moves the AUC from 0.806 to 0.804: nothing. A weak start is just a low-capacity start, which the averages already contain. And PCA, hierarchical clustering and DBSCAN show these are not real groups but a continuum that I cut into three.

Second, an LSTM, a neural network that reads the weeks one by one, in order. It's the strongest test of the shape idea. It reaches 0.818 against 0.806, but that's within noise: just changing the random seed moves it between 0.80 and 0.83.

Third, the show summaries, with TF-IDF and naive Bayes. On their own they're weak, 0.59, and they add nothing significant. But the words are telling: "play" or "family" point to early closings, "score" or "jazz" to long runs. The text separates plays from musicals, and many star limited engagements are plays. So it points at exactly what the box office can't see, but the summaries are too short to carry it.

Fourth, how early. With one week of data, which has no shape at all, the AUC is already 0.77; four weeks give 0.80 and eight 0.84. More weeks mainly measure the level more precisely.

So the answer to question two is the level: how full, how much, how expensive. The shape of the start adds nothing, and four different tests agree.

## 6. Q3: How long will a run last? (1 min 30) — slide 8

Knowing whether a show closes, the next question is when. That's much harder. The best model, a Gaussian process, explains about a third of the variance in run length, and is off by a typical factor of 1.7. Its strength is that it gives a range, and the ranges are honest: 94% of test shows fall inside their 90% interval. But a typical interval runs from 6 to 68 weeks, so not something to bet on.

The regression has to drop the shows still running in 2020. A survival model keeps them, and confirms the same drivers: a higher ticket price cuts the weekly risk of closing by about a third. Interesting detail: the weekly gross, the top driver before, adds nothing here, because gross is basically seats times share sold times price, and the model already has all three.

## 7. Q4: What should a producer do? (2 min 30) — slides 9–10

The model can say which shows are at risk, but not precisely when. So the producer decides under uncertainty.

First, the probabilities must be right. My main model ranks well but says 48% chance of closing on average, when 73% close. That's because I used class weights: with seven closers for three survivors, each survivor counted about 2.3 times, so the model wouldn't ignore them. Good for ranking, but it pushes every probability towards 50%. Refitted without weights, the ranking stays the same and the average prediction is 71%.

Then the decision. The producer plans the closing when the probability passes a threshold, and a high threshold means you only close when you're sure. At every threshold from 0.30 to 0.95, the model beats both simple rules, close everything or close nothing. In dollars, with an assumed margin of 15% of gross, closing shows above 70% would have saved about 47 million on the test shows, but at 50% you'd lose 90 million, because you kill shows that would have made money for a year. Be selective.

Last, a decision taken once ignores that new information arrives every week. Closing is irreversible, so it's an option to abandon, an optimal stopping problem. I solved it with Q-learning and checked it against dynamic programming: they agree in 98 to 100% of the states. With a 70% break-even, the learned policy beats keeping every show by 11 million and the impatient rule, closing as soon as a show loses money, by 35 million: waiting has value. But at an 80% break-even, the impatient rule wins. Expensive shows rarely recover, and the model learned from weeks producers chose to keep playing, so it's too optimistic.

## 8. The code (1 min) — screen recording

Here is the repository. `src/broadway.py` defines every choice once: the eight-week gap, the four weeks, the 2010 split. The twelve notebooks follow the stages of the work, and `run_all.sh` runs them in order in about ten minutes; the README maps each notebook to the four questions. *(Open one notebook, for example 03, and scroll through the outputs.)*

## 9. Conclusion (1 min) — slide 11

To conclude. Can closing be predicted? Yes, an AUC of about 0.81, whatever the model. What carries the signal? The level of revenue, not the shape of the start. How long will a run last? Hard to say: honest but wide ranges. What should a producer do? Use calibrated probabilities, be selective, and wait before closing unless the show is very expensive to run.

The main limitation is the limited engagements; the next step would be data on planned run length, type of show and reviews.

I used Claude throughout the project to write the code and help draft the paper; each code file says what was requested, and the paper's appendix gives the declaration.

Thank you.

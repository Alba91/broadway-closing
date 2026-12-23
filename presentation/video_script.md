# Video script (the text of the recorded presentation, 12 min 30 s)

Record the voice first, then play it back while moving through the slides in Present mode and recording the screen. Lines in [brackets] are directions, not to be read. Leave a short silence between slides, and about 10 seconds at the GitHub part.

## Slide 1: Title

Hello, my name is Alexandre Levenishti, and this is my semester project for the Advanced Data Analytics course at HEC Lausanne. My question is simple: does the box office of a Broadway show in its first weeks predict whether it will close early?

## Slide 2: After four weeks, a producer must decide

A Broadway production is an investment. Every week, the producers pay the theatre, the cast and the crew, and they only get their money back if the show runs long enough. Most shows never get there: in my data, seven runs out of ten close within six months.

So the decision that matters comes early. After one month, a producer knows how many seats were sold, at what price, and in what theatre, and he has to choose: keep paying, or close.

My question is whether those first four weeks predict that a show will close within six months. I answer it in four steps, each raised by the previous one. Can closing be predicted at all? If so, what carries the signal? Can we also say how long a run will last? And what should a producer do with these predictions?

The topic is close to my own world: I have worked as a stagehand at the Opéra de Lausanne since 2018.

## Slide 3: The data

Now, the data. I use the weekly box-office figures of every Broadway production from 1985 to 2020, published by Playbill and released as an open data set by the TidyTuesday project: 47,524 show-weeks in total. For each week, I have the gross revenue, the ticket prices, the seats sold and the share of the theatre that was filled. A price index puts every amount in 2020 dollars.

The key cleaning step was to see that a title is not a run. A Streetcar Named Desire came to Broadway four separate times between 1988 and 2012, each time as a new production. Same story, but each production has its own start and its own end. So when a title disappears for more than eight weeks, its return counts as a new run, while a short holiday break stays within the same run.

Finally, I keep only the runs whose outcome I can observe. I drop the shows already playing in 1985, because I never see their first month, and those that opened too close to the end of the data. This leaves 1,147 runs, and 71 percent of them close within six months.

## Slide 4: The method

Next, the method. For every run, I build eleven features from the first four weeks only, such as the share of seats sold and how it changes, the real weekly gross, the real ticket price and the size of the theatre.

To test the models honestly, I split the data in time: I train on the 777 runs that opened before 2010, and test once on the 370 runs from 2010 to 2019. A producer in 2012 cannot learn from 2015, so the model should not either.

To measure performance, I do not use accuracy: since 71 percent of shows close, a model that always says "this show will close" is already right 71 percent of the time. Instead, I use the AUC. Take one show that closed and one that survived: the AUC is the share of such pairs where the model gives the higher risk to the show that closed. An AUC of 0.5 is a coin flip, and 1 is a perfect ranking.

## Slide 5: Q1: Can closing be predicted?

So, the first question: can closing be predicted from the first four weeks? The answer is yes. The logistic regression reaches an AUC of 0.81, so it ranks about eight pairs out of ten correctly.

I compared it with other classifiers from the course: a random forest, a neural network and k-nearest neighbours. As the chart shows, they all reach about the same level. This tells us that the limit comes from the data, not from the model: if there were complex patterns, the flexible models would have pulled ahead. They did not, so the simple model is enough.

Is it luck? I repeated the exercise with four different cut-off years, and the AUC stays between 0.75 and 0.81. Removing the opening year changes nothing, so it is not a calendar trend.

And what does the model look at? Mostly the level of the box office: the weekly gross, the theatre size, the share of seats sold and the ticket price. A show that fills a large theatre at high prices tends to stay open.

## Slide 6: Q1: Where the model fails

It is also instructive to look at where the model fails. The shows it gets most wrong are ones it considered safe, but which closed within six months anyway: Hugh Jackman, Back on Broadway, Lucky Guy with Tom Hanks, or The Audience with Helen Mirren.

All of them were sold out. And yet they closed early, because they were limited engagements: a star agrees to play for a fixed number of weeks, and then leaves. For these shows, closing was the plan, not a failure. Nothing in my data says that a show was booked for a fixed period, and this is the main limitation of the project.

## Slide 7: Q2: Types of start

This brings me to the second question. Everything the model uses measures a level: how full the theatre is, how much it earns, how expensive the tickets are. So does the shape of the start add anything? Imagine two shows that are both 70 percent full on average over their first month. One is building, from 60 to 80 percent. The other is fading, from 80 to 60 percent. Once we know the average, does the direction still matter? I tested this in four ways.

The first test is clustering. With k-means, I grouped the starts into three types: strong, building and weak. These types do differ: 62 percent of strong starts close within six months, against 88 percent of weak starts. But adding them to the model moves the AUC from 0.806 to 0.804, so they add nothing: a weak start is simply a start with low attendance, which the averages already capture. And principal component analysis and DBSCAN show that these are not natural groups, but one continuum that I had cut into three.

## Slide 8: Q2: Four tests, one answer

The second test is an LSTM, a neural network that reads the weeks one by one, in order. If any pattern in the sequence mattered, it would find it. It reaches 0.818 against 0.806, but that is within noise: changing its random seed alone moves it between 0.80 and 0.83.

The third test uses the short text summary of each show. On its own, the text predicts poorly, and adding it brings no significant gain. But the words are telling: "play" or "family" point to early closings, "score" or "jazz" to long runs. So the text mostly separates plays from musicals, which is exactly what the box office cannot see, but the summaries are too short to carry it.

The fourth test asks how early the signal appears. With a single week of data, which has no shape at all, the AUC is already 0.77, and with four weeks, 0.80.

So the answer to the second question is clear: what matters is the level. Whether a start is building or fading adds nothing that survives the noise, and four different tests agree.

## Slide 9: Q3: How long will a run last?

The third question is when a show will close: how long will a run last? This is much harder.

The best model here is a Gaussian process. It explains about a third of the variation in run length, with a typical error of a factor of 1.7. Its strength is that it gives a range rather than a single number, and the ranges are honest: 94 percent of the test runs fall inside their 90 percent interval. But a typical range goes from 6 to 68 weeks, which is not something a producer could bet on.

A survival model, which also keeps the shows still running in 2020, confirms the same drivers. The ticket price is the strongest: a higher price cuts the weekly risk of closing by about a third.

## Slide 10: Q4: From prediction to decision

This leads to the last question: what should a producer do with all this? The model says which shows are at risk, but not precisely when, so the producer decides under uncertainty.

First, the probabilities must be right. My main model ranks the shows well, but on average it predicts a 48 percent chance of closing, when 73 percent of the test shows close. This is because I gave the surviving shows extra weight during training, so the model would not ignore them. Refitted without these weights, the ranking stays the same and the average prediction becomes 71 percent, very close to reality.

Then comes the decision. A producer closes a show when its probability of closing passes a threshold. As the chart on the right shows, at every threshold between 0.30 and 0.95, following the model does better than both simple rules: closing every show, or closing none.

To put this in money, I assumed, as an illustration, a weekly margin of 15 percent of gross. Closing the shows above a 70 percent probability would then have saved about 47 million dollars on the test shows. But a 50 percent threshold would have lost about 90 million, because it closes too many shows that would have survived. The lesson is to be selective.

## Slide 11: Q4: The option to abandon, then the code on GitHub

So far, the producer decides once, after four weeks. In reality, he can decide every week, as new information arrives. Closing is irreversible, so it is an option to abandon, and choosing when to exercise it is an optimal stopping problem. I solved it with Q-learning, a reinforcement learning method, and checked it against an exact solution by dynamic programming.

The table compares three policies. With a break-even capacity of 70 percent, the learned policy earns 11 million dollars more than keeping every show, and 35 million more than an impatient rule that closes a show as soon as it loses money. So waiting has value. But with a break-even of 80 percent, the impatient rule wins: expensive shows rarely recover, and the model, learned from shows that producers chose to keep, is too optimistic.

[Switch to GitHub, on the README]

Before concluding, here is the code. Everything is in a public GitHub repository. The file broadway.py defines every choice in one place, such as the eight-week gap between runs and the 2010 split. The twelve notebooks follow the stages of the work, and one script runs them all in about five minutes on Nuvolos. This table in the README links each notebook to the four questions.

[Open notebook 03 and scroll through the outputs]

And here is the classification notebook, with all its results saved.

[Back to the deck, slide 12]

## Slide 12: Conclusion

To conclude, here are the four answers. Can closing be predicted? Yes, with an AUC of about 0.81 after four weeks, whatever the model. What carries the signal? The level of the box office, not the shape of the start. How long will a run last? That is much harder to say: the ranges are trustworthy, but wide. And what should a producer do? Use calibrated probabilities, be selective, and wait before closing, unless the show is very expensive to run.

The main limitation is the limited engagements. The next step would be to add the planned length of each run, the type of show, the reviews and the Tony Awards, and to build a risk score that updates every week.

Finally, I used Claude, an AI assistant, throughout the project, to write the code and help draft the paper. Each code file states what was requested, and the paper's appendix gives the full declaration.

Thank you for your attention.

# How it works

This follows one game through the code, with the reason for each choice.

## 1. Play-by-play to team games (`data.py`)

Every play has an **EPA** value: how much it changed the points a team should expect to score. EPA per play is a better guide to the future than points or yards, because it values a third-down conversion properly and doesn't reward empty yards.

Three adjustments make it steadier:

- Plays are capped at ±4.5 EPA. A pick-six says a lot about one game and little about the next.
- When a team's win chance is below 4% or above 96%, plays count 0.35, because teams stop playing normally.
- Kneel-downs, spikes and two-point tries are dropped.

## 2. Opponent-adjusted ratings (`ratings.py`)

A raw average treats a good day against the best defense like a good day against the worst. Instead, every past game is one equation:

```
EPA per play = league average + offense[team] − defense[opponent] + home edge
```

Solving all of them together gives an offense and a defense rating for all 32 teams. Two things are added to ordinary least squares:

- **Weights.** A game's weight halves every 9 weeks, and an offseason counts as 8 extra weeks.
- **A ridge penalty.** Early in a season there are few games, so the ratings would swing wildly. The penalty pulls them toward average unless the evidence is strong.

The same method is applied to success rate, passing EPA, early-down EPA, special teams, points, and past betting lines.

**Why use past betting lines?** They hold information that isn't in the play-by-play, such as how much an injury matters. The line for the game being predicted is never used.

## 3. Quarterbacks (`ratings.py`)

A quarterback's rating is his decayed EPA per dropback, shrunk toward a prior:

```
rating = (his EPA above average + (−0.09) × 260) / (his dropbacks + 260)
```

In words: assume a quarterback is somewhat below average until he has a few hundred dropbacks that say otherwise. That suits a backup nobody has seen much of.

The team's other ratings already include whoever has been playing. So what goes into the model is the **change**: this week's starter minus the average behind the team's recent games. If the usual starter plays, that is close to zero.

## 4. Injuries and weather (`context.py`)

For each team, add up the snap shares of regulars who are out, by position group, then subtract what the team has recently been missing. A tackle who has been out for six weeks is already in the ratings. One who went down on Friday is not.

## 5. The model (`model.py`)

Ridge regression on about 20 features. It isn't the fanciest choice, but there are only about 285 games a season and the signal is weak, which is where simple models hold up and flexible ones memorize.

The training target is the average of **what happened** and **what the line expected**. One final score is mostly noise (the standard deviation around the line is about 13 points), so the line works as a steadier teacher. It is only used for games already played.

## 6. From a margin to a win chance (`scores.py`)

About one NFL game in seven is decided by exactly three points. A bell curve doesn't know that. So the code starts with a bell-shaped grid over every final score, then reweights it until scores and margins show up as often as they really do. Win probability is the sum over all the scores where the home team is ahead, plus half of the ties.

## 7. Testing (`backtest.py`)

**Walk-forward:** to predict 2023, fit on 2016 to 2022. Then add 2023 and predict 2024. Shuffling the games would let the model learn from the future, which is the most common way that sports models fool their authors.

The gap to the closing line comes with a bootstrap interval, made by resampling the games 10,000 times, because a small gap over a few hundred games can be luck.

## 8. The live record (`live.py`)

A backtest can always be tuned until it looks good, even by accident. A forecast that is saved before kickoff can't. The log is append-only, late rows are ignored, and a scheduled job commits each update.

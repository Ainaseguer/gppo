# We like airplanes 

## Looking at ```main.py```

The main file doesnt work. gives a huge error when trying to run it with the normal commands because some functions got deprecated. I am looking into how to fix that.

Fixed it by deleting a line in simulator_rl.py. I guess I will also look at the whole simulation directory next to understand how that works

> line 264 loads the yaml config file into main (the ```cfg``` variable)

> I recoded the main function because it was full of duplicate code and was really hard to read

> The function at line 149 configures the tracker object and selects the path where the metrics will be saved

> The function at line 162 reports the metrics for return and entropy (same ones as in the original code but im not sure what they mean)

> The function at line 177 is just so execute runs will not be duplicated 3 separate times

> The function at line 181 replaces 3 of the original if statements, it checks whether the config is in train or eval mode and whether we are trying to execute something or not, and runs the training/evaluation and displays the metrics at the end. Unfortunately the README.md is not very clear so I don't know how to access all the options to check everything

> The function at 210 replaces the rest of the if statements and it configures the Bayesian Optimiser with settings I am yet to understand and then it trains it (performin hyperparameter tuning)

> The huge commented block at line 293 is the old spaghetti code that god replaced, check it at your own risk

## Looking at the metrics

**What was there before**

- Two metric trackers: ```metrictracker.py``` (old) and ```metrictrackerNEW.py``` (new). Only the new one was actually used; the old one was only imported by ```wandblogger.py``` and never really did anything.
- The scores were computed with numpy in a slow Python loop: for every episode it re-sampled the runs 100 times one by one to get the confidence interval.

**What is there now**

- Only one tracker: ```metrictracker.py``` (the old one is deleted and the new one took its name). I updated the imports in ```main.py```, ```eval.py``` and ```metrictrackercallback.py```.
- The scores are computed with PyTorch, all at once instead of in a loop. The plotting is now about 40x faster.
- What it measures is the same: the IQM (the average of the middle 50% of the runs, so one very good or very bad run doesn't skew it) and a 95% confidence interval around it, for every episode.
- The IQM gives exactly the same numbers as before. The confidence interval changes a tiny bit every time because it is random, but you can now pass a ```seed``` to make it the same every time.
- I moved over the plot that shows each agent next to the random agent (one small plot per agent) and fixed its layout. Nothing calls it yet.

> What is actually measured: the return of every episode (for all agents) and the loss, value loss, policy loss and entropy of every training update (only for GPPO, SB_PPO doesn't record them)

> Things I noticed but did not change yet: we only train 1 run, so the confidence interval is meaningless (need 5+ runs); ```get_final_metrics``` has ```last_ep = 10000``` hardcoded so it prints NaN; and the W&B callback logs something every single step, which is very slow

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

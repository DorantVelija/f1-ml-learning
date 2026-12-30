# Hi ^_^ 
I am currently taking Stanford's DeepLearning.Ai course on Machine Learning, I have just finished the first week of Supervised Machine Learning: Regression and Classification. It is great fun so far! As I learn more by doing, I decided to go and code something by just looking at notes taken during the course, with no outside ai help. Although some was needed at the end, as I am not that familiar with numpy (decided to scrap anyway...)

# The project
As per my Data Mining class project, where I analysed F1 pre-season testing data, I decided to do something similar and try to find patterns etc. on self implemented algorithms~  

# Currently
As of right now, I just want to check simple tyre temperature versus lap-time and how it affects it :). I will be going along with the course as it is organised. 

![F1 Car flying gif](https://media.giphy.com/media/v1.Y2lkPTc5MGI3NjExbHNoZ241ajMxZnI2dHlmZzIxbG13a2w0bjRxODYxOWNqZDRtdm91eCZlcD12MV9naWZzX3NlYXJjaCZjdD1n/342Zsv5S4W8XC/giphy.gif)

# Figures as of now
I have just completed the implementation, and tested with some data. Plotted the data in a 3d space to see how w and b change over time, coming to the settled cost score.

![Cost Score](f1-linear-regression-onevar/figures/descent_alpha_0.05_testdata.png)

## Fastest time by driver :)
```python
fastest_laps = df.groupby("Driver", as_index=False)["LapTimeSec"].min()
```

![Fastest Laps Per Driver](f1-linear-regression-onevar/figures/fastest_laps_driver.png)

## Fitted this to real data from Daniel Ricciardo, with input 44C, however I need to figure out why error rate is still quite high.
![Fastest Laps Per Driver](f1-linear-regression-onevar/figures/descent_alpha_1e-06_ricciardo.png)

I also added some nicer formatting, most importantly 
```python
def GradientDescent(start_w, start_b, x, alpha, x_list, y_list, steps, print_rate = 100, save_rate = 1):
```
to limit printing and saving error logs. 

## more formatting... 
```python 
def sec_to_minsec(x):
```
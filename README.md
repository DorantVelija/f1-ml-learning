# Hi ^_^

I am currently taking Stanford's **DeepLearning.Ai** course on Machine Learning, I have just finished the first week of *Supervised Machine Learning: Regression and Classification*. It is great fun so far!

As I learn more by doing, I decided to go and code something by just looking at notes taken during the course, with **no outside ai help**. Although some was needed at the end, as I am not that familiar with `numpy` *(decided to scrap anyway...)*

---

## The project

As per my Data Mining class project, where I analysed **F1 pre-season testing data**, I decided to do something similar and try to find patterns etc. on self implemented algorithms~

## Currently

As of right now, I just want to check simple **tyre temperature** versus **lap-time** and how it affects it :). I will be going along with the course as it is organised.

![F1 Car flying gif](https://media.giphy.com/media/v1.Y2lkPTc5MGI3NjExbHNoZ241ajMxZnI2dHlmZzIxbG13a2w0bjRxODYxOWNqZDRtdm91eCZlcD12MV9naWZzX3NlYXJjaCZjdD1n/342Zsv5S4W8XC/giphy.gif)

---

## Figures as of now

I have just completed the implementation, and tested with some data. Plotted the data in a 3d space to see how `w` and `b` change over time, coming to the settled cost score. Fastest time by driver plotted aswell :)

```python
fastest_laps = df.groupby("Driver", as_index=False)["LapTimeSec"].min()
```

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="f1-linear-regression-onevar/figures/descent_alpha_0.05_testdata.png" width="100%" />
    </td>
    <td width="50%" valign="top">
      <img src="f1-linear-regression-onevar/figures/fastest_laps_driver.png" width="100%" />
    </td>
  </tr>
</table>

---

**Fitted this to real data from Daniel Ricciardo, with input `44C`**, however I need to figure out why error rate is still quite high.

![Lap Prediction Ricciardo at 10,000 steps](f1-linear-regression-onevar/figures/descent_alpha_1e-06_ricciardo.png)

I also added some nicer formatting, most importantly

```python
def GradientDescent(start_w, start_b, x, alpha, x_list, y_list, steps, print_rate = 100, save_rate = 1):
```

to limit printing and saving error logs.

### more formatting...

```python
def sec_to_minsec(x):
```

---

## January 1st. Happy new year!

anyway, I adjusted the parameters to the following:

```python
LinearRegression(x, alpha, ric_laps["TrackTemp"].tolist(), ric_laps["LapTimeSec"].tolist(), 5000000, 10000, 3000)
```

**5 million** steps, **10,000** printing rate, **3000** saving rate *(for the graphing of descent movement in 3d space)*

```python
alpha = 5.0e-4
```

Which gave out

![Lap Prediction Ricciardo at 10,000 steps](f1-linear-regression-onevar/figures/descent_alpha_0.0005_ricciardo.png)

**With:**

```
Prediction: 84.75224694512279 for w: 0.07800615693957327 b: 81.31997603978157 error: 0.6658819090247927
```

Some graphs of the error rate on 2 million steps, not sure which one is more useful/ easier to look at. I'm trying my hardest with matplotlib :p 
<p align="center">
  <img src="f1-linear-regression-onevar/figures/error_rate_0.0005_ricciardo.png" width="48%" />
  <img src="f1-linear-regression-onevar/figures/error_rate_x_0.0005_ricciardo.png" width="48%" />
</p>
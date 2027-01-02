import numpy as np
import pandas as pd
import matplotlib
import linear_regression

matplotlib.use('MacOSX')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import axes3d


# just a helper function to make formatting look nice...
def sec_to_minsec(x):
    x = float(x)
    min = x // 60
    sec = x - (min * 60)
    return f"{round(min)}:{sec:.3f}"


df = pd.read_csv("data/hungary_2024.csv")

# %% Figure One - Best lap time by driver
fastest_laps = df.groupby("Driver", as_index=False)["LapTimeSec"].min()
fastest_laps = fastest_laps.sort_values("LapTimeSec")
fastest_laps["LapTimeFormatted"] = fastest_laps["LapTimeSec"].apply(sec_to_minsec)
fig = plt.figure(figsize=(10, 4))
plt.scatter(
    fastest_laps["Driver"],
    fastest_laps["LapTimeFormatted"],
    c=fastest_laps["LapTimeSec"],
    cmap="Reds_r",
    edgecolors="black",
)
plt.savefig(f"figures/fastest_laps_driver.png", dpi=200)
plt.show()

alpha = 5.0e-2

# %% Figure Two - Gradient Descent at work on a test data set, hidden function 2x.
alpha = 5.0e-2
x = 4
[j, w, b, y], errors = linear_regression.LinearRegression(x, alpha, [1, 2, 3], [2, 4, 6], 1000, 100, 1)

costs, ws, bs = zip(*errors)
fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(projection="3d")
ax.plot(ws, bs, costs, color="gray", linewidth=1)
ax.scatter(ws, bs, costs, c=costs, cmap="Reds_r")
ax.set_xlabel("w")
ax.set_ylabel("b")
ax.set_zlabel("cost")
ax.set_title("Gradient Descent path taken (moving w and b), for the lowest cost score \nTest data, function 2x",
             color="#800000")
plt.savefig(f"figures/descent_alpha_{alpha}_testdata.png", dpi=200)
plt.show()

# %% Figure Three - Gradient Descent for Ricciardo laps, track temp vs laptime
df = pd.read_csv("data/hungary_2024.csv")
alpha = 5.0e-4
x = 44.0  # for this track temp xo.

ric_laps = df[df["Driver"] == "RIC"][["LapTimeSec", "TrackTemp"]]

[j, w, b, y], ric_error_rate = linear_regression.LinearRegression(x, alpha, ric_laps["TrackTemp"].tolist(),
                                                                  ric_laps["LapTimeSec"].tolist(), 2000000, 10000, 10)

costs_ric, ws_ric, bs_ric = zip(*ric_error_rate)
fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(projection="3d")
ax.plot(ws_ric, bs_ric, costs_ric, color="#00843D", linewidth=1, alpha=0.6)
ax.scatter(ws_ric, bs_ric, costs_ric, c=costs_ric, cmap="YlGn_r")
ax.set_xlabel("w")
ax.set_ylabel("b")
ax.set_zlabel("cost")
ax.set_title(
    f"Gradient Descent cost score path for Driver: RICCIARDO (AUS)\n"
    f"Predicted value: {sec_to_minsec(y)}s for input: {x}°C\n"
    f"Final w: {round(w, 4)}  b: {round(b, 4)}",
    color="#00843D"
)
plt.savefig(f"figures/descent_alpha_{alpha}_ricciardo.png", dpi=200)
plt.show()

errors_axis = [row[0] for row in ric_error_rate]
errors_axis.pop(0)
first_ws, *rest_ws = ws_ric
first_bs, *rest_bs = bs_ric

fig = plt.figure(figsize=(8, 6))
ax1 = fig.add_subplot()
ax1.set_title("Gradient Descent Error Rate (Error (x) vs. Bs (y), Ws as Colour)")
sctr = ax1.scatter(x=errors_axis, y=rest_bs, c=rest_ws, cmap='RdYlGn')
plt.colorbar(sctr, ax=ax1, format='%f')
ax1.set_yscale('log')
plt.savefig(f"figures/error_rate_x_{alpha}_ricciardo.png", dpi=200)

plt.show()
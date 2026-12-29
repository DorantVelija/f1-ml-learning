import numpy as np
import pandas as pd
import matplotlib
import linear_regression
matplotlib.use('MacOSX')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import axes3d

df = pd.read_csv("data/hungary_2024.csv")
fastest_laps = df.groupby("Driver", as_index=False)["LapTimeSec"].min()
fastest_laps = fastest_laps.sort_values("LapTimeSec")
fig = plt.figure(figsize=(10, 4))
plt.scatter(
    fastest_laps["Driver"],
    fastest_laps["LapTimeSec"],
    c=fastest_laps["LapTimeSec"],
    cmap="Reds_r",
    edgecolors="black",
)
plt.savefig(f"figures/fastest_laps_driver.png", dpi=200)
plt.show()

alpha = 5.0e-2
errors = linear_regression.LinearRegression(4, alpha, [1, 2, 3], [2, 4, 6], 1000)

costs, ws, bs = zip(*errors)
fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(projection="3d")
ax.plot(ws, bs, costs, color="gray", linewidth=1)
ax.scatter(ws, bs, costs, c=costs, cmap="Reds_r")
ax.set_xlabel("w")
ax.set_ylabel("b")
ax.set_zlabel("cost")
ax.set_title("Gradient Descent path taken (moving w and b), for the lowest cost score")
plt.savefig(f"figures/descent_alpha_{alpha}.png", dpi=200)
plt.show()

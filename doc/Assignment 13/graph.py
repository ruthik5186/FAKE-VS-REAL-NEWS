import matplotlib.pyplot as plt

cities = [
    "Andaman Islands",
    "Gokarna, Karnataka",
    "Goa",
    "Jorhat",
    "Kashmir",
    "Lakshadweep",
    "Leh, Ladakh",
    "Meghalaya",
    "Ooty, Tamil Nadu",
    "Rishikesh",
    "Spiti Valley, HP",
    "Udaipur",
    "Varanasi",
    "Wayanad, Kerala",
]

max_temp = [31, 33, 34, 30, 14, 30, 4, 22, 21, 28, -1, 31, 31, 28]
min_temp = [24, 26, 25, 18, 6, 28, -6, 13, 16, 16, -12, 17, 18, 21]

plt.figure(figsize=(14, 7))

# Plot maximum temperatures with red markers
plt.plot(
    cities,
    max_temp,
    color="crimson",
    marker="o",
    markersize=7,
    linestyle="-",
    linewidth=1.5,
    label="Maximum Temp (°C)",
)

# Plot minimum temperatures with blue markers
plt.plot(
    cities,
    min_temp,
    color="royalblue",
    marker="o",
    markersize=7,
    linestyle="-",
    linewidth=1.5,
    label="Minimum Temp (°C)",
)

# Add temperature labels near each point
for i, (mx, mn) in enumerate(zip(max_temp, min_temp)):
  plt.text(
      i,
      mx + 1,
      f"{mx}°",
      ha="center",
      va="bottom",
      fontsize=9,
      fontweight="bold",
      color="crimson",
  )
  plt.text(
      i,
      mn - 1.5,
      f"{mn}°",
      ha="center",
      va="top",
      fontsize=9,
      fontweight="bold",
      color="royalblue",
  )

# Chart styling
plt.title(
    "India Weather: Maximum & Minimum Temperatures",
    fontsize=14,
    fontweight="bold",
    pad=15,
)
plt.xlabel("City / State", fontsize=12, fontweight="bold")
plt.ylabel("Temperature (°C)", fontsize=12, fontweight="bold")
plt.xticks(rotation=90, ha="right", fontsize=10)
plt.grid(True, linestyle="--", alpha=0.5)
plt.axhline(0, color="gray", linestyle=":", linewidth=1)  # Reference line at 0°C
plt.legend(frameon=True, facecolor="white", edgecolor="none")

plt.tight_layout()
plt.show()
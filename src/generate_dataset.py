import os
import numpy as np
import pandas as pd

os.makedirs("database", exist_ok=True)
np.random.seed(42)

# Crop profiles: (N_range, P_range, K_range, temp_range, hum_range, ph_range, rain_range, textures)
crop_profiles = {
    "Rice": ((70, 100), (35, 60), (35, 45), (20, 27), (80, 85), (5.5, 6.8), (180, 280), ["Clay Loam", "Silt Loam"]),
    "Wheat": ((80, 120), (40, 60), (30, 50), (15, 24), (50, 70), (6.0, 7.5), (50, 100), ["Loam", "Clay Loam"]),
    "Maize": ((60, 100), (35, 60), (15, 25), (18, 27), (55, 75), (5.8, 7.0), (60, 110), ["Loam", "Sandy Loam"]),
    "Mango": ((10, 30), (15, 35), (25, 40), (27, 35), (45, 60), (5.5, 7.2), (90, 130), ["Sandy Loam", "Loam"]),
    "Tomato": ((80, 120), (50, 80), (50, 80), (20, 28), (60, 75), (6.0, 6.8), (60, 100), ["Loam", "Sandy Loam"]),
    "Potato": ((90, 130), (60, 90), (80, 120), (15, 22), (70, 85), (5.0, 6.2), (50, 85), ["Sandy Loam", "Loam"]),
    "Pepper Bell": ((70, 100), (45, 70), (45, 70), (21, 29), (60, 75), (5.8, 6.8), (60, 95), ["Loam", "Silt Loam"]),
}

rows = []
samples_per_crop = 250  # Total 1750 rows

for crop, (n_r, p_r, k_r, t_r, h_r, ph_r, r_r, textures) in crop_profiles.items():
    for _ in range(samples_per_crop):
        rows.append({
            "N": round(np.random.uniform(*n_r), 1),
            "P": round(np.random.uniform(*p_r), 1),
            "K": round(np.random.uniform(*k_r), 1),
            "temperature": round(np.random.uniform(*t_r), 2),
            "humidity": round(np.random.uniform(*h_r), 2),
            "ph": round(np.random.uniform(*ph_r), 2),
            "rainfall": round(np.random.uniform(*r_r), 1),
            "soil_texture": np.random.choice(textures),
            "label": crop
        })

df = pd.DataFrame(rows)

# Introduce 2% missing values to validate SimpleImputer inside the pipeline
for col in ["N", "ph", "soil_texture"]:
    missing_idx = df.sample(frac=0.02, random_state=42).index
    df.loc[missing_idx, col] = np.nan

df.to_csv("database/crop_recommendation.csv", index=False)
print(f"Dataset generated successfully! Shape: {df.shape}")
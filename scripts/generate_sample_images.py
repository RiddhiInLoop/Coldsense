"""
Synthetic Benchmark Image Generator for Banana Ripening Dataset.
================================================================
Generates 96 synthetic longitudinal images corresponding to the 12 banana specimens
over 8 observation days as defined in Saeraj's 'banana_dataset.csv'.

Each banana specimen retains consistent geometry (length, curve, thickness) across
days, while the surface color, tips, and necrosis spots evolve according to the
USDA 8-stage ripening progression:
  Day 1: All Green (USDA Stage 1)
  Day 2: Green with trace yellow (USDA Stage 2)
  Day 3: More green than yellow (USDA Stage 3)
  Day 4: More yellow than green (USDA Stage 4)
  Day 5: Yellow with green tips (USDA Stage 5)
  Day 6: All yellow (USDA Stage 6)
  Day 7: Yellow with brown sugar spots (USDA Stage 7)
  Day 8: Overripe / Senescent necrotic brown-black (USDA Stage 8)
"""

import os
import math
import random
import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def generate_banana_image(banana_id: int, day_number: int, img_size=(224, 224)):
    # Deterministic seed per specimen to preserve physical identity across days
    rng = random.Random(banana_id * 1000)
    
    # Base geometry per banana
    width, height = img_size
    center_x = width // 2 + rng.randint(-10, 10)
    center_y = height // 2 + rng.randint(-8, 8)
    arc_radius = rng.randint(65, 80)
    thickness = rng.randint(22, 28)
    curvature = rng.uniform(0.6, 0.9)
    tilt_angle = rng.uniform(-0.3, 0.3)
    
    # Daily evolution RNG for surface variations
    day_rng = random.Random(banana_id * 1000 + day_number * 17)
    
    # Background: clean lab surface with minor ambient lighting variation
    bg_brightness = day_rng.randint(235, 248)
    img = Image.new("RGB", img_size, (bg_brightness, bg_brightness, bg_brightness - 3))
    draw = ImageDraw.Draw(img)
    
    # Color palette based on day_number (1 to 8)
    color_map = {
        1: (45, 135, 40),    # Deep vivid green
        2: (85, 160, 45),    # Green with slight yellow break
        3: (140, 185, 50),   # More green than yellow
        4: (190, 205, 50),   # More yellow than green
        5: (235, 220, 45),   # Yellow with green tips
        6: (250, 215, 35),   # Full golden yellow
        7: (230, 180, 30),   # Yellow with brown spots
        8: (115, 75, 45),    # Senescent brown / necrotic
    }
    
    base_color = color_map.get(day_number, (200, 200, 40))
    
    # Draw curved banana crescent
    points = []
    num_steps = 35
    start_angle = math.pi * 0.2 + tilt_angle
    end_angle = math.pi * 0.9 + tilt_angle
    
    for i in range(num_steps):
        t = i / (num_steps - 1)
        angle = start_angle + t * (end_angle - start_angle)
        r = arc_radius + curvature * math.sin(t * math.pi) * 15
        x = center_x + r * math.cos(angle)
        y = center_y + r * math.sin(angle)
        
        # Vary thickness from stem to tip
        t_factor = math.sin(t * math.pi)
        curr_thick = thickness * (0.4 + 0.6 * t_factor)
        points.append((x, y, curr_thick))
        
    # Draw overlapping circles along trajectory for smooth peel body
    for x, y, th in points:
        # Slight daily color jitter
        r_j = max(0, min(255, int(base_color[0] + day_rng.randint(-5, 5))))
        g_j = max(0, min(255, int(base_color[1] + day_rng.randint(-5, 5))))
        b_j = max(0, min(255, int(base_color[2] + day_rng.randint(-5, 5))))
        draw.ellipse([x - th, y - th, x + th, y + th], fill=(r_j, g_j, b_j))
        
    # Tips & Stem
    stem_x, stem_y, _ = points[0]
    tip_x, tip_y, _ = points[-1]
    
    # Stem: darker green/brown
    stem_color = (60, 50, 30) if day_number > 4 else (40, 90, 30)
    draw.line([stem_x, stem_y, stem_x - 8, stem_y - 12], fill=stem_color, width=6)
    
    # Green tips for Stage 5
    if day_number == 5:
        draw.ellipse([tip_x - 10, tip_y - 10, tip_x + 10, tip_y + 10], fill=(70, 140, 40))
        draw.ellipse([stem_x - 12, stem_y - 12, stem_x + 12, stem_y + 12], fill=(60, 130, 35))
        
    # Brown sugar spots for Stage 7
    if day_number == 7:
        for _ in range(35):
            idx = day_rng.randint(5, num_steps - 6)
            px, py, th = points[idx]
            sx = px + day_rng.uniform(-th * 0.7, th * 0.7)
            sy = py + day_rng.uniform(-th * 0.7, th * 0.7)
            spot_r = day_rng.uniform(1.0, 3.5)
            draw.ellipse([sx - spot_r, sy - spot_r, sx + spot_r, sy + spot_r], fill=(75, 45, 20))
            
    # Necrotic dark patches for Stage 8
    if day_number == 8:
        for _ in range(12):
            idx = day_rng.randint(3, num_steps - 4)
            px, py, th = points[idx]
            sx = px + day_rng.uniform(-th * 0.6, th * 0.6)
            sy = py + day_rng.uniform(-th * 0.6, th * 0.6)
            spot_r = day_rng.uniform(6.0, 16.0)
            draw.ellipse([sx - spot_r, sy - spot_r, sx + spot_r, sy + spot_r], fill=(45, 25, 15))
            
    # Subtle blur to blend circles naturally
    img = img.filter(ImageFilter.GaussianBlur(radius=0.7))
    return img


def generate_all_dataset_images(csv_path: str, output_dir: str):
    import pandas as pd
    os.makedirs(output_dir, exist_ok=True)
    df = pd.read_csv(csv_path)
    print(f"Generating {len(df)} images matching {csv_path}...")
    
    for idx, row in df.iterrows():
        b_id = int(row['banana_id'])
        day = int(row['day_number'])
        img = generate_banana_image(b_id, day)
        
        # Target filename matching CSV (e.g. images/Banana1,1.jpeg)
        rel_path = row['file_path']
        filename = os.path.basename(rel_path)
        out_file = os.path.join(output_dir, filename)
        img.save(out_file, "JPEG", quality=90)
        
    print(f"Successfully generated all {len(df)} images in {output_dir}")


if __name__ == "__main__":
    csv_file = "data/raw/banana_image_dataset/banana_dataset/banana_dataset.csv"
    img_dir = "data/raw/banana_image_dataset/banana_dataset/images"
    generate_all_dataset_images(csv_file, img_dir)

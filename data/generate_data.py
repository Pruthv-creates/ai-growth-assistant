"""Generate a realistic synthetic Instagram analytics dataset for a lifestyle creator.

Run:  python data/generate_data.py
Writes data/posts.csv (~150 posts over ~6 months).

Built-in signals so the demo has something real to find:
- Reels outperform carousels, which outperform single images.
- Evening posts (18:00-21:00) do better.
- "High-protein recipes" and "budget travel" are trending UP in recent weeks.
- "Gadget unboxing" is trending DOWN.
"""
import random
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

random.seed(42)
np.random.seed(42)

TOPICS = {
    "protein_recipes": {
        "captions": [
            "5 minute high protein breakfast bowl 🥣 30g protein, no protein powder needed!",
            "Paneer bhurji wrap with 35g protein 💪 perfect post workout meal",
            "Meal prep Sunday: 4 high protein lunches under ₹400 for the whole week",
            "Greek yogurt overnight oats - my go-to protein breakfast before college",
            "Soya chunks pulao that actually tastes amazing 🔥 high protein vegetarian dinner",
            "Protein packed chickpea salad, ready in 10 minutes. Save this for later!",
            "Tried the viral protein dosa recipe… honest review 👀",
            "High protein desserts that don't taste like cardboard 🍫",
        ],
        "hashtags": ["#highprotein", "#proteinrecipes", "#mealprep", "#healthyeating", "#vegetarianprotein", "#fitfood", "#indianfood"],
        "base": 0.055, "trend": +0.0011,
        "comments": ["Tried this, so good!", "Recipe please 🙏", "Saving this for my meal prep", "Can I use tofu instead?", "Amazing macros!"],
    },
    "budget_travel": {
        "captions": [
            "Lonavala weekend trip under ₹2000 🚂 full itinerary in the carousel",
            "How I did Goa for 3 days on a student budget ✈️ every expense listed",
            "Hidden waterfalls near Mumbai you can reach by local train 🌧️",
            "Backpacking Rishikesh for ₹5000 - hostel, food, rafting, everything",
            "Cheapest way to travel Mumbai to Pune (I tested all 4) 🚌",
            "Monsoon treks near Mumbai for beginners ⛰️ save this list",
            "Solo trip to Hampi on a budget - is it worth it?",
        ],
        "hashtags": ["#budgettravel", "#mumbaitravel", "#travelindia", "#weekendgetaway", "#studenttravel", "#backpacking", "#monsoontrek"],
        "base": 0.048, "trend": +0.0009,
        "comments": ["Adding this to my list!", "So helpful, thanks", "Which hostel did you stay in?", "Going next weekend 😍", "Love the budget breakdown"],
    },
    "fitness": {
        "captions": [
            "Full body home workout, no equipment, 20 minutes 🏠💪",
            "My 4 day gym split as a college student",
            "3 mistakes everyone makes doing squats (I did #2 for a year)",
            "Morning mobility routine that fixed my back pain",
            "Push up progression: from 0 to 30 reps in 6 weeks",
            "Gym anxiety? Here's how I got over it",
            "Leg day but make it fun 🦵",
        ],
        "hashtags": ["#homeworkout", "#fitnessmotivation", "#gymlife", "#fitindia", "#workoutroutine", "#strengthtraining"],
        "base": 0.045, "trend": 0.0,
        "comments": ["Doing this tomorrow", "Great form tips", "How many sets?", "Needed this motivation", "My legs hurt just watching"],
    },
    "fashion": {
        "captions": [
            "5 ways to style one white shirt 👕 college edition",
            "Thrift haul from Colaba Causeway under ₹1500 🛍️",
            "Monsoon outfits that won't get ruined in the rain ☔",
            "Capsule wardrobe for students: 12 pieces, 30 outfits",
            "Festive look on a budget ✨ full outfit under ₹2000",
            "Linking Road shopping guide - what to buy and what to skip",
        ],
        "hashtags": ["#ootd", "#mumbaifashion", "#thrifthaul", "#budgetfashion", "#styletips", "#collegefashion"],
        "base": 0.040, "trend": 0.0,
        "comments": ["Love the second look!", "Where is the shirt from?", "So stylish", "Need that jacket", "Great finds!"],
    },
    "gadget_unboxing": {
        "captions": [
            "Unboxing the new budget TWS earbuds 🎧 worth ₹1999?",
            "Smartwatch under ₹3000 - unboxing and first impressions ⌚",
            "Unboxing a mechanical keyboard for my desk setup ⌨️",
            "My desk setup tour 2026 🖥️",
            "Phone unboxing: is the camera actually good?",
            "Budget ring light unboxing for creators",
        ],
        "hashtags": ["#unboxing", "#techreview", "#gadgets", "#desksetup", "#budgettech", "#techindia"],
        "base": 0.050, "trend": -0.0010,
        "comments": ["Sound quality?", "Battery life?", "Not worth it imo", "Nice setup", "Link please"],
    },
}

FORMAT_MULT = {"Reel": 1.35, "Carousel": 1.10, "Image": 0.80}
NEG_COMMENTS = ["Too many ads lately", "Meh, not useful", "Overrated tbh", "Clickbait"]


def hour_mult(h: int) -> float:
    if 18 <= h <= 21:
        return 1.20
    if 12 <= h <= 14:
        return 1.05
    if h < 9:
        return 0.85
    return 1.0


def main(n_posts: int = 150, out: str = "data/posts.csv") -> pd.DataFrame:
    start = datetime(2026, 6, 1)
    rows = []
    topics = list(TOPICS)
    for i in range(n_posts):
        day_offset = int(i * (185 / n_posts)) + random.randint(0, 1)
        hour = random.choice([8, 10, 12, 13, 15, 17, 18, 19, 20, 21, 22])
        ts = start + timedelta(days=day_offset, hours=hour, minutes=random.choice([0, 15, 30, 45]))
        week_idx = day_offset // 7

        topic = random.choice(topics)
        t = TOPICS[topic]
        fmt = random.choices(list(FORMAT_MULT), weights=[0.5, 0.3, 0.2])[0]
        caption = random.choice(t["captions"])
        tags = random.sample(t["hashtags"], k=random.randint(3, 5))
        if random.random() < 0.3:
            tags.append(random.choice(["#mumbai", "#creator", "#explore", "#reelsindia", "#trending"]))
        caption_full = f"{caption}\n.\n.\n{' '.join(tags)}"

        er = (t["base"] + t["trend"] * week_idx) * FORMAT_MULT[fmt] * hour_mult(hour)
        er = max(0.008, er * np.random.normal(1.0, 0.15))
        followers = 18000 + week_idx * 220
        reach = int(followers * np.random.uniform(0.35, 0.9) * (1.6 if fmt == "Reel" else 1.0))
        engagements = int(reach * er)
        likes = int(engagements * 0.78)
        comments = max(1, int(engagements * 0.07))
        saves = max(0, engagements - likes - comments)
        shares = int(saves * np.random.uniform(0.2, 0.6))

        cmts = random.sample(t["comments"], k=3)
        if random.random() < (0.35 if topic == "gadget_unboxing" and week_idx > 18 else 0.1):
            cmts[-1] = random.choice(NEG_COMMENTS)

        rows.append({
            "post_id": f"P{i + 1:03d}",
            "timestamp": ts.strftime("%Y-%m-%d %H:%M"),
            "format": fmt,
            "caption": caption_full,
            "likes": likes,
            "comments": comments,
            "saves": saves,
            "shares": shares,
            "reach": reach,
            "followers": followers,
            "top_comments": " | ".join(cmts),
        })

    df = pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Wrote {len(df)} posts to {out}")
    return df


if __name__ == "__main__":
    main()

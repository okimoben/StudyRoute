
import pandas as pd
from pathlib import Path

# 1. Dataset Analysis

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "ai_konu_dataset.csv"

df = pd.read_csv(DATA_PATH)

# Standardize column names and topic labels

df = df.rename(columns={
    "metin": "question",
    "konu": "topic"
})

df["topic"] = df["topic"].replace({
    "makine_ogrenmesi": "machine_learning",
    "derin_ogrenme": "deep_learning",
    "arama_algoritmalari": "search_algorithms",
    "optimizasyon": "optimization"
})

print("\n--- FIRST 5 ROWS ---")
print(df.head())

print("\n--- DATASET SHAPE ---")
print(df.shape)

print("\n--- COLUMN NAMES ---")
print(df.columns.tolist())

print("\n--- DATA TYPES ---")
print(df.dtypes)

print("\n--- CLASS DISTRIBUTION ---")
print(df["topic"].value_counts())

print("\n--- MISSING VALUES ---")
print(df.isnull().sum())

print("\n--- EMPTY TEXTS ---")
print(df["question"].str.strip().eq("").sum())

print("\n--- UNIQUE QUESTIONS ---")
print(df["question"].nunique())

# 2. Initial Group Assignment

df["group_id"] = range(1, len(df) + 1) #range(1, len(df) + 1) ifadesi 1'den 1000'e kadar grup numarası oluşturuyo

print("\n--- INITIAL GROUP ASSIGNMENT ---")
print(df.head(10))

print("\n--- TOTAL INITIAL GROUPS ---")
print(df["group_id"].nunique())






# 3. Exact Duplicate Detection

exact_duplicates = df[df.duplicated(subset="question", keep=False)]

print("\n--- EXACT DUPLICATE QUESTIONS ---")
print(exact_duplicates.sort_values("question").to_string(index=False))

# Merge groups of identical questions
df["group_id"] = df.groupby("question")["group_id"].transform("min")

print("\n--- GROUPS AFTER EXACT DUPLICATE MERGING ---")
print(df["group_id"].nunique())

print("\n--- NUMBER OF MERGED GROUPS ---")
print(len(df) - df["group_id"].nunique())

print("\n--- EXACT DUPLICATES AFTER GROUP MERGING ---")
print(df[df.duplicated(subset="question", keep=False)].sort_values("group_id").to_string(index=False)
)


#- duplicated() → Birebir aynı soruları buluyor.
#- keep=False → Tekrar eden soruların ilk örneği dahil tamamını gösteriyor.
#- groupby("metin") → Soruları metinlerine göre grupluyor.
#- transform("min") → Aynı sorulara mevcut grup numaralarından en küçüğünü veriyor.

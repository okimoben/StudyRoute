
import pandas as pd
from pathlib import Path
import re
import unicodedata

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






# 4. Text Normalization


def normalize_question(text):
    # Unicode standardization
    text = unicodedata.normalize("NFC", str(text))

    # Lowercase conversion
    text = text.casefold()

    # Remove instruction prefixes at the beginning
    prefixes = [
        "please explain",
        "please describe",
        "lütfen açıkla",
        "lütfen açıklar mısın",
        "explain",
        "describe",
        "define",
        "açıkla",
        "açıklayınız",
        "tanımla"
    ]

    for prefix in prefixes:
        text = re.sub(
            rf"^{re.escape(prefix)}\s*[:,]?\s+",
            "",
            text
        )

    # Remove instruction suffixes at the end
    suffixes = [
        "please explain",
        "please describe",
        "explain",
        "describe",
        "açıkla",
        "açıklayınız",
        "tanımla"
    ]

    for suffix in suffixes:
        text = re.sub(
            rf"\s+{re.escape(suffix)}[.!?]*$",
            "",
            text
        )

    # Remove punctuation while preserving hyphens
    text = re.sub(r"[^\w\s-]", "", text)

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text



# Create normalized question column
df["normalized_question"] = df["question"].apply(normalize_question)

print("\n--- NORMALIZATION EXAMPLES ---")
print(
    df[["question", "normalized_question"]]
    .head(15)
    .to_string(index=False)
)

# Find normalized duplicate candidates
normalized_duplicates = df[
    df.duplicated(subset="normalized_question", keep=False)
].copy()

print("\n--- NORMALIZED DUPLICATE CANDIDATES ---")
print(
    normalized_duplicates
    .sort_values("normalized_question")
    .to_string(index=False)
)

# Count new normalized matches
normalized_group_count_before = df["group_id"].nunique()


# Find new matches created by normalization -> Bu kontrol sayesinde Exact Duplicate aşamasında zaten bulunan eşleşmeleri,
# normalization sayesinde yeni yakaladığımız eşleşmelerden ayırabileceğiz.

new_normalized_matches = (
    df.groupby("normalized_question")
    .filter(lambda x: x["question"].nunique() > 1)
)

print("\n--- NEW NORMALIZATION MATCHES ---")

print(
    new_normalized_matches[
        ["question", "normalized_question", "topic", "group_id"]
    ].sort_values("normalized_question").to_string(index=False)
)

# Merge groups with identical normalized questions **en küçük mevcut grup numarasını koruyor**
df["group_id"] = (
    df.groupby("normalized_question")["group_id"]
    .transform("min")
)

print("\n--- GROUPS AFTER NORMALIZATION ---")
print(df["group_id"].nunique())

print("\n--- NEW GROUPS MERGED ---")
print(normalized_group_count_before - df["group_id"].nunique())

print("\n--- TOTAL GROUPS MERGED ---")
print(len(df) - df["group_id"].nunique())

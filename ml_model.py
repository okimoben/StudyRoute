# ==================================================
# 1. IMPORTS
# ==================================================
import pandas as pd

# ==================================================
# 2. DATASET LOADING AND ANALYSIS
# ==================================================

df = pd.read_csv("data/ai_konu_dataset.csv")

print(df.head()) #ilk 5 satır
print("df.shape:\n", df.shape) #satır sütun sayısı
print("df.columns:\n", df.columns) #sütun isimleri
print("df.dtypes:\n",df.dtypes) #sütunların veri türlerini gösteriyo

print("\n times every subject is mentioned :\n",df["konu"].value_counts())

print("\n missing values: \n",df.isnull().sum()) 
    #isnull() hangi hücrelerde eksik değer var
    #sum() her sütundaki eksik değerlerin sayısı

print("\n number of exact duplicate questions:\n", df["metin"].duplicated().sum())

print("\nAll rows involved in exact duplicates:\n", df[df["metin"].duplicated(keep=False)])

word_counts = df["metin"].str.split().str.len()

print("\nQuestion length statistics:\n", word_counts.describe())

label_counts = df.groupby("metin")["konu"].nunique()

conflicting_labels = label_counts[label_counts > 1]

print("\nQuestions with conflicting labels:\n", conflicting_labels)

print("\nNumber of questions with conflicting labels:\n", len(conflicting_labels))

words = df["metin"].str.lower().str.split().explode()

print("\nTotal number of words:\n", len(words))

print("\nNumber of unique words:\n", words.nunique())

print("\n20 most frequent words:\n", words.value_counts().head(20))
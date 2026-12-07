
import pandas as pd
from pathlib import Path

data_folder = Path("data")
csv_files = list(data_folder.rglob("*.csv"))

if not csv_files:
    print("No CSV files found inside data folder!")

for file in csv_files:
    print("\n" + "=" * 50)
    print("FILE:", file.name)

    try:
        header = pd.read_csv(file, nrows=0, encoding="latin1")
        label_col = next(
            (col for col in header.columns if col.strip().lower() == "label"),
            None
        )

        if label_col is None:
            print("Label column not found!")
            continue

        counts = {}

        for chunk in pd.read_csv(
            file,
            usecols=[label_col],
            chunksize=100000,
            encoding="latin1"
        ):
            labels = chunk[label_col].astype(str).str.strip()
            values = labels.value_counts()

            for label, count in values.items():
                counts[label] = counts.get(label, 0) + int(count)

        for label, count in counts.items():
            print(f"{label}: {count:,}")

    except Exception as e:
        print("Error:", e)

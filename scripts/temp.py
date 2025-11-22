import csv

def fix_csv(input_path, output_path):
    out = []
    with open(input_path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            fixed = [col.replace("\n", " ") for col in row]
            out.append(fixed)

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerows(out)

import glob

for path in glob.glob("data/processed/edge*.csv"):
    fix_csv(path, path)

for path in glob.glob("data/processed/node*.csv"):
    fix_csv(path, path)
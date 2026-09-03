"""
check_blanks.py -- finds images whose concentration caption was blank/missing.
These get silently counted as 'negative' by ingest_heic.py -- verify by hand
that they're actually meant to be negatives before trusting the neg count.

Usage: python3 check_blanks.py concentrations.csv
"""
import sys, pandas as pd

c = pd.read_csv(sys.argv[1])
blanks = c[c['concentration_raw'].isna() | (c['concentration_raw'].astype(str).str.strip()=='')]
print(f"Found {len(blanks)} image(s) with a blank/missing concentration caption:\n")
for _, row in blanks.iterrows():
    print(f"  {row['image']:25} (source: {row.get('source_heic','?')})  -> auto-assigned negative (molar=0)")
print("\nOpen these images / check your notes and confirm they were truly negative")
print("controls. If any were meant to be a real concentration, fix their")
print("concentration_molar value in the CSV by hand before running analysis.")

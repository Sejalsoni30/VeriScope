# Hand-Built Hindi / Hinglish Dataset Schema (Step 9)

Place your curated 50–100+ sample CSV at `data/external/hinglish_news.csv`
(raw `.csv` files are git-ignored by `.gitignore` — keep them local or on
private Hugging Face Datasets / Google Drive).

## Required Columns

| Column | Type | Values |
|---|---|---|
| `text` | string | Headline or short claim in Devanagari Hindi or Romanized Hinglish |
| `label` | string or int | `REAL` (`0`) or `FAKE` (`1`) |
| `language` *(optional)* | string | `hi` or `hinglish` (auto-detected if omitted) |
| `source` *(optional)* | string | Verified fact-check link or news outlet (e.g., AltNews, BoomLive, PIB, BBC Hindi) |

## Collection Guidelines
- Balance classes roughly **50% REAL / 50% FAKE**.
- Avoid copy-pasting `"FACT CHECK:"` or `"FAKE:"` prefixes into `text` (that causes trivial leakage!).
- Include both **Devanagari** (`सरकार ने...`) and **Romanized Hinglish** (`Viral video mein daava...`).
- Never scrape or fabricate labels — verify every sample against primary news or IFCN fact-checkers.

## Example Rows (Synthetic Format Illustration Only)
```csv
text,label,language,source
"Sarkar ne naya solar subsidy scheme announce kiya jo official portal par uplabdh hai.",REAL,hinglish,manual_format_example
"Viral message mein daava kiya ja raha hai ki kal se saare ATM band rahenge.",FAKE,hinglish,manual_format_example
```

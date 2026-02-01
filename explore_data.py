from numbers_parser import Document
import pandas as pd
from pathlib import Path

script_dir = Path(__file__).parent
data_dir = script_dir.parent / 'data'
processed_dir = data_dir.parent / 'data' / 'processed'
processed_dir.mkdir(exist_ok=True)

print("=" * 80)
print("EXTRACTING ALL SHEETS FROM .NUMBERS FILES")
print("=" * 80)

numbers_files = list(data_dir.glob('*.numbers'))

for filepath in numbers_files:
    print(f"\n{'=' * 80}")
    print(f"FILE: {filepath.stem}")
    print(f"{'=' * 80}")

    try:
        doc = Document(filepath)

        print(f"\nFound {len(doc.sheets)} sheets")

        for sheet_idx, sheet in enumerate(doc.sheets):
            sheet_name = sheet.name
            print(f"\n  Sheet {sheet_idx + 1}: '{sheet_name}'")

            if len(sheet.tables) == 0:
                print(f"    (No tables in this sheet)")
                continue

            for table_idx, table in enumerate(sheet.tables):
                try:
                    data = table.rows(values_only=True)

                    if len(data) <= 1:
                        print(f"    Table {table_idx + 1}: Empty or no data")
                        continue

                    df = pd.DataFrame(data[1:], columns=data[0])
                    df = df.dropna(how='all', axis=0)
                    df = df.dropna(how='all', axis=1)

                    print(f"    Table {table_idx + 1}:")
                    print(f"      Shape: {df.shape[0]} rows × {df.shape[1]} columns")

                    if df.shape[0] > 0:
                        print(f"      Columns: {list(df.columns)}")
                        print(f"      First 3 rows:")
                        print(df.head(3))

                        clean_sheet_name = sheet_name.replace('/', '_').replace(' ', '_')
                        output_name = f"{filepath.stem}_{clean_sheet_name}.csv"
                        output_path = processed_dir / output_name
                        df.to_csv(output_path, index=False)
                        print(f"      ✓ Saved to: processed/{output_name}")

                except Exception as e:
                    print(f"    Error: {e}")

    except Exception as e:
        print(f"ERROR: {e}")

print("\n" + "=" * 80)
print("DONE! Check data/processed/ folder")
print("=" * 80)
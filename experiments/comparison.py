import os
from typing import List, Dict, Any
import pandas as pd


def generate_comparison_table(records: List[Dict[str, Any]], output_dir: str, filename: str = "comparison_table.csv") -> pd.DataFrame:
    """Save and format a comparison DataFrame from experiment evaluation records."""
    os.makedirs(output_dir, exist_ok=True)
    df = pd.DataFrame(records)
    csv_path = os.path.join(output_dir, filename)
    df.to_csv(csv_path, index=False)

    md_path = os.path.join(output_dir, filename.replace(".csv", ".md"))
    try:
        md_text = df.to_markdown(index=False)
    except ImportError:
        md_text = df.to_string(index=False)
    with open(md_path, "w") as f:
        f.write(md_text)
    return df

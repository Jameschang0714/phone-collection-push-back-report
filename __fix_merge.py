from pathlib import Path
path = Path('app/processing.py')
text = path.read_text(encoding='utf-8')
text = text.replace("    summary = groups.merge(daily, on=\"collector_id\", how=\"right\")\n", "    summary = groups.merge(daily, on=\"collector_id\", how=\"inner\")\n")
path.write_text(text, encoding='utf-8')

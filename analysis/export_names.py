import csv
from pathlib import Path
def rows(f):
 with open(f,encoding='utf-8-sig') as fp:return list(csv.reader(fp))
ids=dict(rows('group_names.csv')[1:])
ids.update(zip('P1 P2 P3 P4 U1 U2 U3 U4 U5 U6 A'.split(),list(ids.values())))
out=Path('results');out.mkdir(exist_ok=True)
for f in Path('nav40/analysis').glob('*.csv'):
 data=rows(f)
 a=Path('author40/analysis')/f.name
 if a.exists():data+=rows(a)[1:]
 for r in data[1:]:
  for j in range(2 if f.stem=='pairs' else 1):r[j]=ids[r[j]]
 with (out/f.name).open('w',newline='',encoding='utf-8-sig') as fp:csv.writer(fp).writerows(data)

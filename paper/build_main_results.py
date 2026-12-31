"""Generate the primary practical dense versus Focus-aViT comparison."""
import argparse
import csv
from pathlib import Path

parser=argparse.ArgumentParser()
parser.add_argument('--evidence',type=Path,default=Path('../paper_evidence'))
parser.add_argument('--output',type=Path,default=Path('tables/main_results.tex'))
args=parser.parse_args()
def read(path):
    with path.open(newline='',encoding='utf8') as f:return list(csv.DictReader(f))
sources=[
    ('RTX 3050',read(args.evidence/'baseline/summary.csv')),
    ('T4',read(args.evidence/'cross_device/T4/summary.csv')),
    ('L4',read(args.evidence/'cross_device/L4/summary.csv')),
]
lines=[r'\begin{tabular}{@{}llrrrrrrr@{}}',r'\toprule',
       r' & & \multicolumn{2}{c}{Quality (\%)} & \multicolumn{2}{c}{Tokens/frame} & \multicolumn{2}{c}{Step (ms)} & \\',
       r'\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}',
       r'GPU & Dataset & Dense & Ours & Dense & Ours & Dense & Ours & Speedup \\',
       r'\midrule']
for index,(gpu,rows) in enumerate(sources):
    for dataset,metric,label in [('davis','JF','DAVIS'),('vost','J','VOST')]:
        ref=next(r for r in rows if r['dataset']==dataset and r['arm']=='dense_default_fast')
        proposed=next(r for r in rows if r['dataset']==dataset and r['arm']=='latest')
        assert int(ref['videos'])==int(proposed['videos'])==(30 if dataset=='davis' else 70)
        result=[gpu,label]
        for key,precision in [(metric,2),('tokens',1),('step_ms',2)]:
            result.extend(f"{float(r[key]):.{precision}f}" for r in (ref,proposed))
        ratio=float(ref['step_ms'])/float(proposed['step_ms'])
        result.append('$'+f'{ratio:.2f}'+r'\times$')
        lines.append(' & '.join(result)+r' \\')
    if index<2:lines.append(r'\midrule')
lines.extend([r'\bottomrule',r'\end{tabular}'])
args.output.write_text('\n'.join(lines)+'\n',encoding='utf8',newline='\n')

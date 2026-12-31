"""Rebuild the cross-device table from independently verified result summaries."""
import argparse,csv,json
from pathlib import Path
parser=argparse.ArgumentParser()
parser.add_argument('--evidence',type=Path,default=Path('../paper_evidence'))
parser.add_argument('--output',type=Path,default=Path('tables/cross_device.tex'))
args=parser.parse_args()
rows=[r'\begin{tabular}{llrrrrrrr}',r'\toprule',r'GPU & Method & \multicolumn{3}{c}{DAVIS} & \multicolumn{4}{c}{VOST} \\',r'\cmidrule(lr){3-5}\cmidrule(lr){6-9}',r' & & J\&F & Tokens & ms & J & $J_{\mathrm{last}}$ & Tokens & ms \\',r'\midrule']
for gpu in ('T4','L4'):
    path=args.evidence/'cross_device'/gpu
    audit=json.loads((path/'audit.json').read_text())
    assert audit['video_arms']==300 and audit['object_arms']==525 and audit['frames']==29457
    with (path/'summary.csv').open(newline='',encoding='utf8') as stream:
        records={(r['dataset'],r['arm']):r for r in csv.DictReader(stream)}
    for arm,label in [('dense_default_fast','Dense default'),('dense_tf32_fast','Dense FP32/TF32'),('latest','Focus-aViT')]:
        d=records['davis',arm];v=records['vost',arm]
        assert int(d['videos'])==30 and int(v['videos'])==70
        vals=[f"{float(d['JF']):.2f}",f"{float(d['tokens']):.1f}",f"{float(d['step_ms']):.2f}",f"{float(v['J']):.2f}",f"{float(v['Jlast']):.2f}",f"{float(v['tokens']):.1f}",f"{float(v['step_ms']):.2f}"]
        rows.append(' & '.join([gpu,label,*vals])+r' \\')
    if gpu=='T4':rows.append(r'\midrule')
rows.extend([r'\bottomrule',r'\end{tabular}'])
args.output.write_text('\n'.join(rows)+'\n',encoding='utf8',newline='\n')


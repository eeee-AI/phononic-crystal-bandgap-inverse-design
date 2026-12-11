"""Recompute the six final gaps from archived DAT files, without Abaqus/ODB."""
from pathlib import Path
import csv,json,re

def frequencies(path):
    text=path.read_text(encoding='ascii',errors='ignore')
    headers=list(re.finditer(r'MODE NO\s+EIGENVALUE',text))
    if not headers:raise ValueError('No frequency table: '+str(path))
    values=[]
    for line in text[headers[-1].end():].splitlines():
        cells=line.split()
        if len(cells)>=4 and re.fullmatch(r'\d+\*?',cells[0]):values.append(float(cells[3]))
        elif values:break
    if len(values)!=20:raise ValueError('Expected 20 real-imaginary eigenvalues')
    return [(values[i]+values[i+1])/2 for i in range(0,20,2)]

def main():
    root=Path(__file__).resolve().parents[1]
    cases=sorted((root/'04_Calculation').glob('C*'))
    if len(cases)!=6:raise ValueError('Expected six case directories; run revised/unpack_data.py first')
    with (root/'02_Data/candidates.csv').open(encoding='utf-8-sig',newline='') as f:records=list(csv.DictReader(f))
    with (root/'02_Data/rounds.csv').open(encoding='utf-8-sig',newline='') as f:summaries=list(csv.DictReader(f))
    assert len(records)==130 and len(summaries)==13
    for summary in summaries:
        group=[r for r in records if r['case']==summary['case'] and r['round']==summary['round']]
        assert len(group)==10
        for field,target,metric in [('FEM_fc_Hz','target_fc_Hz','mean_abs_fc_error_Hz'),('FEM_W_Hz','target_W_Hz','mean_abs_W_error_Hz')]:
            mean=sum(abs(float(r[field])-float(r[target])) for r in group)/10
            assert abs(mean-float(summary[metric]))<.11,(summary['case'],summary['round'],metric)
    for case in cases:
        final=max((r for r in summaries if r['case']==case.name),key=lambda r:int(r['round']))
        assert float(final['mean_abs_fc_error_Hz'])<=.01*float(final['target_fc_Hz'])
        assert float(final['mean_abs_W_error_Hz'])<=.03*float(final['target_W_Hz'])
        rows=[frequencies(case/'frequency_output'/('k%02d.dat'%i)) for i in range(1,23)]
        gaps=[]
        for i in range(9):
            lower=max(row[i] for row in rows);upper=min(row[i+1] for row in rows)
            if upper>lower:gaps.append((i+1,(upper+lower)/2,upper-lower,lower,upper))
        selected=json.loads((case/'selected_candidate.json').read_text(encoding='utf-8'))
        g=gaps[0]
        assert abs(g[1]-selected['fem_center_hz'])<.11,(case.name,g,selected['fem_center_hz'])
        assert abs(g[2]-selected['fem_width_hz'])<.11,(case.name,g,selected['fem_width_hz'])
        with (case/'band_frequencies_Hz.csv').open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.writer(f);writer.writerow(['k_index']+['band_%d_Hz'%i for i in range(1,11)])
            writer.writerows([[i+1]+row for i,row in enumerate(rows)])
        print('%s: fc=%.1f Hz, W=%.1f Hz; verified'%(case.name,g[1],g[2]))
if __name__=='__main__':main()

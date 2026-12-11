"""Check corrected label selection and both partitions without training images."""
from pathlib import Path
import csv,hashlib,importlib.util,json,random,tempfile

ROOT=Path(__file__).resolve().parent
CODE=ROOT/'05_Code'

def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def module(name):
    spec=importlib.util.spec_from_file_location(name,CODE/(name+'.py'))
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def main():
    base=module('prepare_corrected_first_gap_dataset')
    base.SOURCE_DIR=CODE/'dataset_sources'
    audit=json.loads((base.SOURCE_DIR/'source_dataset_audit.json').read_text(encoding='utf-8'))
    for name,item in audit['source_files'].items():
        assert hashlib.sha256((base.SOURCE_DIR/name).read_bytes()).hexdigest()==item['sha256'],name
    paths,fields,by_key,sources,count=base.read_sources()
    rows=[]
    for key,original in by_key.items():
        row=dict(original);row['image_stem']=base.image_stem(row['canonical_model'])
        row['source_files']=';'.join(sorted(sources[key]));rows.append(row)
    rows.sort(key=lambda r:(r['case_key'],int(r['physical_lower_band'])))
    first={}
    for row in rows:first.setdefault(row['case_key'],row)
    selected=[dict(r,gap_rank='1') for r in first.values() if float(r['width_hz'])>1000]
    full=CODE/'outputs/first_gap_gt1000_retrain_20261114'
    assert len(first)==4947 and len(selected)==4516
    assert selected==read(full/'first_gap_width_gt1000_hz.csv')
    shuffled=selected.copy();random.Random(42).shuffle(shuffled)
    split={r['case_key']:('train' if i<3161 else 'validation' if i<3838 else 'test') for i,r in enumerate(shuffled)}
    recorded=read(full/'split_seed42.csv')
    assert len(recorded)==4516 and {r['case_key']:r['split'] for r in recorded}==split
    compat=[[r[k] for k in ['image_stem','r0','r1','r2','t0','t1','t2','physical_lower_band','lower_edge_hz','upper_edge_hz','center_hz','width_hz']] for r in selected]
    with (full/'first_gap_training_compat.csv').open(encoding='utf-8-sig',newline='') as f:assert list(csv.reader(f))==compat
    subset=module('prepare_corrected_2000_feasibility');subset.SOURCE=full
    reference=CODE/'outputs/feasibility_corrected_20261116/small_2000_total'
    with tempfile.TemporaryDirectory(prefix='phononic_subset_',dir=ROOT) as tmp:
        assert Path(tmp).resolve().is_relative_to(ROOT.resolve())
        subset.OUT=Path(tmp);subset.main()
        for name in ['selected_2000_compat.csv','split_manifest.csv']:
            assert (subset.OUT/name).read_bytes()==(reference/name).read_bytes(),name
    print('Verified: 4516 labels; 3161/677/678 full partition; 1400/300/300 subset. No images or FEM regenerated.')

if __name__=='__main__':main()

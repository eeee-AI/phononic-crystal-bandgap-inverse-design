"""Run one archived case in a NEW output folder (22 Abaqus jobs, sequential)."""
from pathlib import Path
import argparse,shutil,subprocess
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('case',choices=['C01_40_10','C02_40_12','C03_40_14','C04_62p5_11','C05_65_11','C06_67p5_11'])
p.add_argument('--output',type=Path,required=True)
p.add_argument('--abaqus',default='abaqus')
p.add_argument('--cpus',type=int,default=2)
a=p.parse_args()
source=Path(__file__).resolve().parents[1]/'04_Calculation'/a.case
a.output.mkdir(parents=True,exist_ok=False)
for path in source.glob('*.inp'):shutil.copy2(path,a.output/path.name)
for index in range(1,23):
    name='k%02d'%index
    subprocess.run([a.abaqus,'job='+name,'input='+name+'.inp','cpus='+str(a.cpus),'interactive','ask_delete=OFF'],cwd=a.output,check=True)

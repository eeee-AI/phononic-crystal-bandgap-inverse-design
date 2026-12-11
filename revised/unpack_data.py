"""Verify and unpack the public data archives without replacing different files."""
from pathlib import Path
import hashlib,json,zipfile

def main():
    root=Path(__file__).resolve().parent
    for item in json.loads((root/'archives/manifest.json').read_text(encoding='utf-8')):
        archive=root/'archives'/item['file']
        if hashlib.sha256(archive.read_bytes()).hexdigest()!=item['sha256']:
            raise ValueError('Invalid archive: '+str(archive))
        with zipfile.ZipFile(archive) as z:
            for entry in z.infolist():
                if entry.is_dir():continue
                target=(root/entry.filename).resolve()
                if not target.is_relative_to(root.resolve()):raise ValueError('Unsafe archive path')
                data=z.read(entry)
                if target.exists():
                    if target.read_bytes()!=data:raise FileExistsError('Existing file differs: '+str(target))
                else:
                    target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
        print(item['file']+': verified and extracted')

if __name__=='__main__':main()

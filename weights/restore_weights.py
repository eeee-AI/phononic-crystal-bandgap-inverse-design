"""Join original checkpoint bytes and verify checksums; no model implementation."""
from pathlib import Path
import hashlib
import json


def main():
    root=Path(__file__).resolve().parent
    manifest=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    for model in manifest['models']:
        destination=root/model['filename']
        if destination.exists():
            if hashlib.sha256(destination.read_bytes()).hexdigest()!=model['sha256']:
                raise FileExistsError('Existing checkpoint differs: '+str(destination))
            print(model['filename']+': already verified')
            continue
        temporary=destination.with_suffix('.pt.partial')
        digest=hashlib.sha256();size=0
        with temporary.open('xb') as stream:
            for part in model['parts']:
                data=(root/part['file']).read_bytes()
                if len(data)!=part['bytes'] or hashlib.sha256(data).hexdigest()!=part['sha256']:
                    raise ValueError('Invalid checkpoint part: '+part['file'])
                stream.write(data);digest.update(data);size+=len(data)
        if size!=model['bytes'] or digest.hexdigest()!=model['sha256']:
            raise ValueError('Reconstructed checkpoint checksum mismatch')
        temporary.rename(destination)
        print(model['filename']+': restored and verified')


if __name__=='__main__':main()

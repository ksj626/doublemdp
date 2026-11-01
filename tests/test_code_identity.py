import hashlib
import json
from pathlib import Path
import tarfile
from doublemdp.experiments.code_identity import current_identity,snapshot_code


def test_exact_content_change_and_archive_roundtrip(tmp_path):
    root=tmp_path/'repository';(root/'doublemdp').mkdir(parents=True);(root/'configs').mkdir();(root/'third_party').mkdir();(root/'environments').mkdir()
    (root/'doublemdp/a.py').write_text('answer = 1\n');(root/'configs/run.json').write_text('{"seed": 7}\n');(root/'environments/runtime.yml').write_text('name: isolated\n')
    (root/'configs/credentials.json').write_text('{"password":"must not archive"}')
    (root/'.env').write_text('SECRET=hidden');(root/'third_party/external.py').write_text('external = 1')
    outside=tmp_path/'outside.py';outside.write_text('never archive symlink content');(root/'doublemdp/link.py').symlink_to(outside)
    first=current_identity(root);snapshot=snapshot_code(tmp_path/'run',root=root)
    assert first['tree_hash']==snapshot['tree_hash'] and snapshot['archive_verified']
    assert set(snapshot['files'])=={'doublemdp/a.py','configs/run.json','environments/runtime.yml'}
    with tarfile.open(snapshot['archive_path'],'r:gz') as archive:
        assert archive.extractfile('doublemdp/a.py').read()==b'answer = 1\n'
        for member in archive.getmembers():assert hashlib.sha256(archive.extractfile(member).read()).hexdigest()==snapshot['files'][member.name]['sha256']
    (root/'third_party/external.py').write_text('external = 2');assert current_identity(root)['tree_hash']==first['tree_hash']
    (root/'doublemdp/a.py').write_text('answer = 2\n');second=current_identity(root);assert second['tree_hash']!=first['tree_hash']
    other=snapshot_code(tmp_path/'run2',root=root);assert other['tree_hash']==second['tree_hash']
    assert json.loads((tmp_path/'run/code_identity.start.json').read_text())['tree_hash']==first['tree_hash']

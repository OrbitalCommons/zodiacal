#!/usr/bin/env python3
"""Synthetic DR4-shaped motion-selection regression, based on ESA fixture schema."""
from pathlib import Path
import json, hashlib
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from astropy_healpix import HEALPix
import astropy.units as u

root=Path('tests/fixtures/gaia-dr4')
original=pq.read_table(root/'thumbnail-eight.parquet')
base=original.to_pylist()[0]
healpix=HEALPix(nside=4096,order='nested')
cases=[('incoming',44.13,10.,-10400.,10.,True),
       ('stationary-1',43.98,9.99,0.,11.,True),
       ('stationary-2',44.02,10.01,0.,12.,True),
       ('stationary-3',44.,10.025,0.,13.,True),
       ('stationary-4',43.97,10.02,0.,14.,True),
       ('outgoing',44.08,10.,10400.,5.,False),
       ('padding-only',44.14,10.,0.,6.,False)]
rows=[];truth=[]
for i,(label,ra,dec,pmra,mag,keep) in enumerate(cases):
    row=dict(base)
    cell=int(healpix.lonlat_to_healpix(ra*u.deg,dec*u.deg))
    assert cell >> 24 == 0
    source_id=(cell<<35)|(i+1)
    row.update(source_id=source_id,ref_epoch=2017.5,ra=ra,dec=dec,pmra=pmra,pmdec=0.,
               parallax=545.,radial_velocity=0.,phot_g_mean_mag=mag,
               winning_source_id_astro=source_id)
    rows.append(row);truth.append(dict(label=label,source_id=source_id,retained_2030=keep))
rows.sort(key=lambda r:r['source_id'])
pq.write_table(pa.Table.from_pylist(rows,schema=original.schema),root/'epoch-ingress.parquet')
(root/'epoch-ingress.json').write_text(json.dumps(truth,indent=2)+'\n')
# All-sky synthetic metadata; only region0 is downloaded. Missing off-cone
# files make accidental whole-catalog acquisition fail in the offline tests.
sizes=[];sums=[]
for region in '0123456789AB':
    path=f'data/region={region}/sector_001/GaiaSource_{region}_001_001.parquet'
    size=(root/'epoch-ingress.parquet').stat().st_size if region=='0' else 1
    digest=hashlib.md5((root/'epoch-ingress.parquet').read_bytes()).hexdigest() if region=='0' else '0'*32
    sizes.append(f'./{path}\t{size}');sums.append(f'{digest}  ./{path}')
(root/'regional-file-sizes.txt').write_text('\n'.join(sizes)+'\n')
(root/'regional-md5sums.txt').write_text('\n'.join(sums)+'\n')
print('linear origin:',base['astrometry_origin'],'bytes:',(root/'epoch-ingress.parquet').stat().st_size)

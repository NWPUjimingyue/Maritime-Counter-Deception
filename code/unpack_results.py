"""Decompress the stored results (results/**/*.gz) so that the figure and table scripts can read them."""
import gzip, os, shutil
from paths import ROOT
n = 0
for d, _, files in os.walk(os.path.join(ROOT, 'results')):
    for f in files:
        if f.endswith('.gz'):
            src, dst = os.path.join(d, f), os.path.join(d, f[:-3])
            if not os.path.exists(dst):
                with gzip.open(src, 'rb') as a, open(dst, 'wb') as b:
                    shutil.copyfileobj(a, b)
                n += 1
print('decompressed', n, 'files')

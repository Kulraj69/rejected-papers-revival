# Downloads the part of each Kepler calibrated full-frame image (FFI) around KIC 8462852 from MAST, using
# HTTP range requests so only ~0.8 MB of each 408 MB file is read: the header of the CCD channel the star
# falls on that season, and a full-width band of +-H rows around the star (which also holds the comparison
# stars). Free, no account. Output: data/ffi/<file>.npz
import numpy as np, requests, os, re, io
from astropy.io import fits
from astropy.wcs import WCS
import lightkurve as lk
BASE = 'https://archive.stsci.edu/missions/kepler/ffi/'
RA, DEC = 301.5643, 44.4568                     # KIC 8462852
H = 90; NX, NY = 1132, 1070
PRI = 5760; EXT_HDR = 8640; EXT = EXT_HDR + 4847040   # byte layout of every Kepler FFI (checked on file size)
os.makedirs('data/ffi', exist_ok=True)
# season -> CCD channel of the target, from its own long-cadence files
season_ch = {}
for lcf in lk.search_lightcurve('KIC 8462852', mission='Kepler', cadence='long', author='Kepler').download_all(download_dir='data/mast'):
    season_ch[int(lcf.meta['SEASON'])] = int(lcf.meta['CHANNEL'])
print('season -> channel', season_ch)
S = requests.Session()
S.mount('https://', requests.adapters.HTTPAdapter(max_retries=requests.adapters.Retry(total=8, backoff_factor=5,
                                                   status_forcelist=[429, 500, 502, 503, 504])))
def get(url, a, b):
    r = S.get(url, headers={'Range': f'bytes={a}-{b - 1}'}, timeout=120); r.raise_for_status()
    assert len(r.content) == b - a, (len(r.content), b - a); return r.content
def read_header(url, off):
    buf = b''
    while True:
        blk = get(url, off + len(buf), off + len(buf) + 2880); buf += blk
        cards = [buf[i:i + 80] for i in range(len(buf) - 2880, len(buf), 80)]
        if any(c.startswith(b'END     ') or c.rstrip() == b'END' for c in cards): break
        if len(buf) > 2880 * 20: raise ValueError('no END card')
    return fits.Header.fromstring(buf.decode('ascii')), len(buf)
for name in open('data/ffi_cal_list.txt').read().split():
    out = f'data/ffi/{name[:-5]}.npz'
    if os.path.exists(out): continue
    url = BASE + name
    ph, pri = read_header(url, 0)
    ch = season_ch[int(ph['SEASON'])]
    eh, hl = None, None
    try:                                  # fast path: the standard layout
        off = pri + (ch - 1) * EXT; eh, hl = read_header(url, off)
        if int(eh.get('CHANNEL', -1)) != ch: eh = None
    except Exception: eh = None
    if eh is None:                        # walk the extensions (some files omit or resize HDUs)
        off = pri
        while True:
            hh, hl = read_header(url, off)
            if int(hh.get('CHANNEL', -1)) == ch: eh = hh; break
            nb = abs(hh['BITPIX']) // 8 * (hh.get('NAXIS1', 0) * hh.get('NAXIS2', 0) if hh.get('NAXIS', 0) else 0)
            off += hl + -(-nb // 2880) * 2880
    EXT_HDR_here = hl
    x, y = WCS(eh).all_world2pix([[RA, DEC]], 0)[0]
    r0, r1 = max(0, int(round(y)) - H), min(NY, int(round(y)) + H + 1)
    raw = get(url, off + EXT_HDR_here + r0 * NX * 4, off + EXT_HDR_here + r1 * NX * 4)
    img = np.frombuffer(raw, '>f4').reshape(r1 - r0, NX).astype(np.float32)
    t = 0.5 * (eh['TSTART'] + eh['TSTOP'])
    np.savez_compressed(out, img=img, row0=r0, x=x, y=y, t=t, season=int(ph['SEASON']), quarter=int(ph['QUARTER']), channel=ch)
    print(name, 'Q', ph['QUARTER'], 'season', ph['SEASON'], 'ch', ch, 't', round(t, 2), 'xy', round(x, 1), round(y, 1), flush=True)

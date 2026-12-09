# Fetches Gaia DR3 stellar radii (FLAME and GSP-Phot) for transiting-planet hosts in pscomppars_transit.csv
# from the ESA Gaia archive TAP service (free, no account). Output: data/gaia_dr3_radii.csv
import pandas as pd, requests, io, time
d = pd.read_csv('data/pscomppars_transit.csv')
ids = sorted({int(s.split()[-1]) for s in d.gaia_dr3_id.dropna()})
out = []
for i in range(0, len(ids), 400):
    chunk = ','.join(map(str, ids[i:i + 400]))
    q = ('SELECT source_id, radius_flame, radius_flame_lower, radius_flame_upper, radius_gspphot, teff_gspphot '
         f'FROM gaiadr3.astrophysical_parameters WHERE source_id IN ({chunk})')
    r = requests.post('https://gea.esac.esa.int/tap-server/tap/sync',
                      data=dict(REQUEST='doQuery', LANG='ADQL', FORMAT='csv', QUERY=q), timeout=300)
    r.raise_for_status(); out.append(pd.read_csv(io.StringIO(r.text))); time.sleep(1)
g = pd.concat(out); g.to_csv('data/gaia_dr3_radii.csv', index=False)
print(len(ids), 'ids,', len(g), 'rows,', g.radius_flame.notna().sum(), 'with FLAME radius')

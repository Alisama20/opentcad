import re, numpy as np

# Indices 0-based en el bloque Data (33 datasets):
# 0 time | Source 1-8 | Gate 9-16 | Bulk 17-24 | Drain 25-32
COL = {
    'time':0,
    'Vs':1,'Vg':9,'Vb':17,'Vd':25,           # OuterVoltage de cada electrodo
    'Is_tot':7,'Ig_tot':15,'Ib_tot':23,'Id_tot':31,  # TotalCurrent
    'Is_e':5,'Id_e':29,
}

def load_plt(path, ncols=33):
    txt = open(path).read()
    m = re.search(r'Data\s*\{(.*)\}', txt, re.S)
    body = m.group(1)
    nums = np.array([float(x) for x in re.findall(r'[-+]?\d+\.?\d*[eE][-+]?\d+|[-+]?\d+\.?\d+', body)])
    n = (len(nums)//ncols)*ncols
    return nums[:n].reshape(-1, ncols)

if __name__ == '__main__':
    import sys
    d = load_plt(sys.argv[1])
    vg = d[:,COL['Vg']]; vd = d[:,COL['Vd']]; idr = d[:,COL['Id_tot']]
    print(f"filas={len(d)}  VG: {vg.min():.3f}..{vg.max():.3f}  VD~{np.median(vd):.3f}")
    print(f"ID(VG=0)   = {idr[0]:.4e} A/um")
    print(f"ID(VG=max) = {idr[-1]:.4e} A/um")
    # IOFF en VG=0, ION en VG=max
    i0 = np.argmin(np.abs(vg-0.0))
    print(f"IOFF(VG~0) = {abs(idr[i0]):.4e} A/um  @VG={vg[i0]:.3f}")

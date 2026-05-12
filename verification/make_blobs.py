"""Generate a synthetic 3-Gaussian-blob point cloud as PolyPhy CSV input.

Output: headerless CSV with columns (x, y, z, weight), units in Mpc-ish.
Reproducible: fixed seed.
"""
import numpy as np

OUT = "data/csv/blobs_synthetic.csv"
N_PER_BLOB = 333
RNG = np.random.default_rng(seed=42)

CENTERS = np.array([
    [-80.0, -60.0,  40.0],
    [ 70.0,  20.0, -30.0],
    [  0.0,  90.0,  60.0],
])
SIGMA = 15.0
WEIGHT_MEAN = 10.0
WEIGHT_STD = 2.0


def main() -> None:
    rows = []
    for cx, cy, cz in CENTERS:
        xyz = RNG.normal(loc=(cx, cy, cz), scale=SIGMA, size=(N_PER_BLOB, 3))
        w = RNG.normal(loc=WEIGHT_MEAN, scale=WEIGHT_STD, size=(N_PER_BLOB, 1))
        w = np.clip(w, 0.5, None)
        rows.append(np.hstack([xyz, w]))
    data = np.vstack(rows)
    np.savetxt(OUT, data, delimiter=",", fmt="%.6f")
    print(f"wrote {len(data)} rows to {OUT}")
    print(f"x range: {data[:,0].min():.1f} .. {data[:,0].max():.1f}")
    print(f"y range: {data[:,1].min():.1f} .. {data[:,1].max():.1f}")
    print(f"z range: {data[:,2].min():.1f} .. {data[:,2].max():.1f}")


if __name__ == "__main__":
    main()

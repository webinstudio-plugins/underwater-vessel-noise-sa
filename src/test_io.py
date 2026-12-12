"""Only test reader in the solution. No trainers, fitted transforms or adaptation."""
from common import *

def read_challenge():
    expected = ["ID"] + [f"m{m:02d}_{b}" for m in range(1,16) for b in BANDS]
    test = pd.read_csv(DATA / "Test.csv", dtype={"ID":str})
    sample_file = next(f for f in (DATA / "sample_submission.csv", DATA / "SampleSubmission.csv") if f.is_file())
    sample = pd.read_csv(sample_file, dtype={"ID":str})
    assert test.columns.tolist() == expected
    assert sample.columns.tolist() == ["ID", *TARGETS]
    assert len(sample) == len(test) == 1500 and set(sample.ID) == set(test.ID)
    for df in (test, sample):
        assert df.ID.notna().all() and df.ID.is_unique
    x = test.set_index("ID").loc[sample.ID].to_numpy(dtype=np.float64).reshape(-1, 15, 25)
    assert not np.isinf(x).any() and np.isfinite(x).any((1, 2)).all()
    x.setflags(write=False)
    return sample[["ID"]].copy(), x

def inspect_layout():
    """Read-only diagnostics. Neither file is ever loaded by fitting or inference."""
    ids, x = read_challenge()
    ok = np.isfinite(x)
    flags = ["".join("1" if v else "0" for v in row) for row in ok.all(axis=1)]
    d = {"csv_shape": [len(x), 376], "feature_layout": list(x.shape), "missing_cells": int((~ok).sum()),
         "missing_by_band": dict(zip(BANDS, (~ok).sum((0,1)).tolist())),
         "fully_observed_band_masks": pd.Series(flags).value_counts().to_dict(),
         "windows_with_time_varying_support": int((ok.any(1) != ok.all(1)).any(1).sum())}
    save_json(OUT / "test_schema_only.json", d)
    ids["valid_cells"] = ok.sum((1,2))
    ids["fully_observed_bands"] = flags
    ids["window_range_db"] = np.nanmax(x, (1,2)) - np.nanmin(x, (1,2))
    ids.to_csv(OUT / "test_readonly_window_ranges.csv", index=False)
    print({k:v for k,v in d.items() if k != "fully_observed_band_masks"},
          "mask types", len(set(flags)), flush=True)

if __name__ == "__main__":
    inspect_layout()

import numpy as np
import pandas as pd

from turbineops.data import DATA_COLUMNS, load_dataset


def test_load_dataset_reads_five_yearly_files(tmp_path):
    for year in range(2011, 2016):
        frame = pd.DataFrame(
            np.ones((3, len(DATA_COLUMNS))),
            columns=DATA_COLUMNS,
        )
        frame.to_csv(tmp_path / f"gt_{year}.csv", index=False)

    result = load_dataset(tmp_path)
    assert len(result) == 15
    assert result["year"].unique().tolist() == [2011, 2012, 2013, 2014, 2015]
    assert result.groupby("year").size().to_dict() == {year: 3 for year in range(2011, 2016)}


def test_load_dataset_accepts_headerless_yearly_file(tmp_path):
    for year in range(2011, 2016):
        frame = pd.DataFrame(np.ones((3, len(DATA_COLUMNS))))
        frame.to_csv(tmp_path / f"gt_{year}.csv", index=False, header=False)

    result = load_dataset(tmp_path)
    assert len(result) == 15
    assert set(DATA_COLUMNS).issubset(result.columns)

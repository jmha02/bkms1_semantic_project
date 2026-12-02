import pandas as pd

from semop.park_dedup import dedupe_parks


def _parks(rows):
    return pd.DataFrame(rows, columns=["park_id", "name", "district", "lat", "lon", "description"])


def test_cross_source_duplicates_keep_major_record():
    parks = _parks([
        ("18", "천호근린공원", "강동구", 37.544474, 127.126345, "rich"),
        ("MP0001", "천호공원", "강동구", 37.544474, 127.126345, "rich2"),
        ("NP0640", "샛마을공원", "강동구", 37.5500, 127.1400, "공원구분: 근린공원"),
        ("11", "샛마을근린공원", "강동구", 37.5503, 127.1403, "rich"),
        ("50", "자매근린공원", "영등포구", 37.517733, 126.93029, "rich"),
        ("MP0005", "앙카라근린공원", "영등포구", 37.517733, 126.93029, "rich"),
    ])
    out, report = dedupe_parks(parks)
    assert set(out.park_id) == {"18", "11", "50"}
    assert dict(zip(report.drop_id, report.keep_id)) == {"MP0001": "18", "NP0640": "11", "MP0005": "50"}
    assert dict(zip(report.drop_id, report.rule))["MP0005"] == "same_point"


def test_distinct_parks_are_kept():
    parks = _parks([
        # two NP parks sharing a geocode but with different names
        ("NP0051", "무학봉공원", "중구", 37.562513, 127.025005, "공원구분: 근린공원, 면적: 1"),
        ("NP0052", "응봉공원", "중구", 37.562513, 127.025005, "공원구분: 근린공원, 면적: 2"),
        # same name, different park type in the NP table
        ("NP0442", "까치산", "강서구", 37.5300, 126.8500, "공원구분: 어린이공원"),
        ("NP0465", "까치산", "강서구", 37.5314, 126.8500, "공원구분: 근린공원"),
        # same core name but different district
        ("80", "상도근린공원", "동작구", 37.5000, 126.9400, "rich"),
        ("NP0861", "상도근린공원", "관악구", 37.5020, 126.9400, "short"),
        # same core name but too far apart
        ("1", "개운산근린공원", "성북구", 37.5900, 127.0300, "rich"),
        ("NP0001", "개운산", "성북구", 37.5900, 127.0400, "short"),
    ])
    out, report = dedupe_parks(parks)
    assert report.empty
    assert len(out) == len(parks)


def test_np_twin_and_labelled_preference():
    parks = _parks([
        ("NP0056", "소귀", "강북구", 37.638564, 127.018698, "공원구분: 어린이공원, 면적: 961.0㎡"),
        ("NP0065", "소귀", "강북구", 37.638564, 127.018698, "공원구분: 어린이공원, 면적: 961.0㎡"),
        ("MP0008", "세곡", "강남구", 37.4650, 127.1050, "rich"),
        ("NP0599", "세곡근린공원", "강남구", 37.4657, 127.1050, "short"),
    ])
    out, report = dedupe_parks(parks, labelled_ids=["NP0599"])
    assert set(out.park_id) == {"NP0056", "NP0599"}
    assert dict(zip(report.drop_id, report.rule)) == {"NP0065": "np_twin", "MP0008": "name"}

import pytest

from video_compare_data.visual_windows import (
    _bounds,
    _changing,
    _continuous,
    _covered,
    _explains_inset,
    _full_hash,
    _single_matte,
    _windows,
)


def test_full_hash_requires_a_unique_continuous_clock():
    frames = [{"timestamp_s": i / 2, "dhash64": str(i)} for i in range(20)]
    points = [
        {"query_s": i / 2, "reference_s": 10 + i / 2, "distance": 2} for i in range(20)
    ]

    def check(chain):
        return _full_hash({"first": {"visual": chain}}, frames)

    assert check(points) == ("first", points)
    assert check(points[1:-1])
    assert not check(points[:-3])
    assert not check(points[:7] + points[10:])
    assert not check(
        points[:10] + [p | {"reference_s": p["reference_s"] + 2} for p in points[10:]]
    )
    assert not _full_hash({k: {"visual": points} for k in ("first", "second")}, frames)
    assert not _full_hash(
        {"first": {"visual": points}}, [f | {"dhash64": "0"} for f in frames]
    )


def test_sparse_search_needs_two_complete_routes_with_one_offset():
    times = set(range(6))
    votes = [(t, t + 5, 1, k, 0.9) for t in times for k in ("sscd", "isc21")]
    assert _covered({"ref": votes}, times)
    assert not _covered({"ref": votes[:-1]}, times)
    assert not _covered({"ref": votes[:-1] + [(5, 20, 1, "isc21", 0.95)]}, times)
    assert not _covered({"first": votes[:6], "second": votes[6:]}, times)
    checks = {0, 2, 3, 5}
    sparse = [p for p in votes if p[3] == "sscd" or p[0] in checks]
    assert _covered({"ref": sparse}, times, checks)
    assert not _covered({"ref": sparse[:-1]}, times, checks)


def test_uncorrelated_inset_still_requires_panel_search():
    pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    from video_compare_data.video_panels import VideoPanels

    panels = VideoPanels(128, 128, [(0, 0, 128, 128), (8, 8, 40, 40)])
    rng = np.random.default_rng(133)
    query = {i: rng.integers(0, 255, (128, 128), dtype=np.uint8) for i in range(48)}
    reference = {2 * i + 1: f.copy() for i, f in query.items()}
    points = [(i / 6, (2 * i + 0.5) / 12, 0.98) for i in query]
    fits = [(22, (1, 0, 1, 0), 4)]
    assert _explains_inset(query, reference, points, fits, panels)
    for i in range(16, 21):
        query[i][8:48, 8:48] = query[i + 1][8:48, 8:48]
    assert not _explains_inset(query, reference, points, fits, panels)


def test_window_votes_need_independent_query_and_source_instants():
    groups = {
        "still": [(t, 11, 1, "sscd", 0.9) for t in (0, 0.5, 1)],
        "single": [(1, t, 1, k, 0.99) for t in (11, 12) for k in ("sscd", "isc21")],
        "clip": [(t, t + 2, 4, "isc21", 0.58) for t in (0, 1, 2)],
    }
    windows = _windows(groups)
    assert len(windows) == 1
    assert windows[0][1:3] == ("clip", 2)


def test_frame_local_borders_and_flat_frames():
    pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    blank = np.zeros((180, 200, 3), dtype=np.uint8)
    inset = blank.copy()
    inset[52:150, 80:124] = 90
    full = np.full_like(inset, 135)
    assert _bounds(blank) == _bounds(full) == (0, 0, 200, 180)
    assert _bounds(inset) == (80, 52, 44, 98)
    cropped = inset[52:150, 80:124]
    area = blank.shape[0] * blank.shape[1]
    assert not _changing({t: full for t in range(20)}, area)
    assert _changing({t: full if t < 11 else cropped for t in range(20)}, area)
    assert not _changing({t: cropped * (t % 2 + 1) for t in range(20)}, area)


def test_matte_requires_only_one_visible_region_throughout():
    from video_compare_data.video_panels import VideoPanels

    panels = VideoPanels(500, 200, [(0, 0, 500, 200), (100, 50, 200, 100)])
    boxes = [(20, 25, 40, 50)] * 12
    assert _single_matte(boxes, 100, panels)
    assert not _single_matte(boxes + [(0, 0, 100, 100)], 100, panels)
    assert not _single_matte([(40, 25, 40, 50)] * 12, 100, panels)


@pytest.mark.parametrize("offset,begin,stop", [(25, 4, 18), (53, 8, 31)])
def test_continuity_follows_zoom_but_stops_at_an_unrelated_cut(offset, begin, stop):
    cv = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(4521)

    def frame():
        return cv.resize(rng.integers(0, 255, (48, 48), dtype=np.uint8), (224, 224))

    query = {i: frame() for i in range(40)}
    reference = {i: frame() for i in range(offset - 3, offset + 85)}
    transform = (0.375, 41, 0.375, 70)
    fits = [(25, transform, begin + 1), (17, transform, stop - 2)]
    assert not _continuous(query, reference, offset / 12, fits)
    for i in range(begin, stop):
        query[i] = cv.resize(reference[2 * i + offset][70:154, 41:125], (224, 224))
    pts = _continuous(query, reference, offset / 12, fits)
    assert len(pts) == stop - begin
    assert all(abs(r - q - (offset - 0.5) / 12) < 1e-6 for q, r, _ in pts)
    assert pts[0][0] == begin / 6 and pts[-1][0] == (stop - 1) / 6


def test_disjoint_sources_survive_window_search(tmp_path, monkeypatch):
    from types import SimpleNamespace

    cv = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    from video_compare_data import visual_windows as windows
    from video_compare_data.comparison import ReferenceLibrary

    library = ReferenceLibrary(tmp_path / "refs.sqlite3")
    rng = np.random.default_rng(37)
    clips = {}
    groups = {}
    query = {}
    with library.connect() as db:
        for i, ref in enumerate(("first", "second")):
            db.execute(
                "INSERT INTO reference_video(id,title,episode,filename,duration_s,frame_count,"
                "text_count,features,sampling_fps) VALUES (?,?,?,?,20,40,0,'{}',2)",
                (ref, ref, "1", ref),
            )
            clips[ref] = {}
            for tick in range(36):
                frame = cv.resize(
                    rng.integers(20, 235, (56, 56), dtype=np.uint8), (224, 224)
                )
                clips[ref][2 * tick + 48] = clips[ref][2 * tick + 49] = frame
                if i * 18 <= tick < (i + 1) * 18:
                    visible = cv.resize(frame, (384, 384)) if i else np.pad(frame, 80)
                    query[tick] = cv.cvtColor(visible, cv.COLOR_GRAY2RGB)
            groups[ref] = [
                (t + i * 3, t + i * 3 + 3.75, 1, "sscd", 0.8)
                for t in (0.25, 1.25, 2.25)
            ]
    library.vector_index = SimpleNamespace(jobs_dir=tmp_path)
    monkeypatch.setattr(library, "_comparison_source", lambda ref, *args: ref)
    monkeypatch.setattr(windows, "_collect", lambda *args: (groups, None))
    monkeypatch.setattr(
        windows,
        "sampled_images",
        lambda path, *args, **kwargs: query if path == "query" else clips[path],
    )
    hits = windows.search_windows(
        library, "query", {"duration_s": 6, "frames": []}, "job"
    )
    assert {h["reference_video"]["id"] for h in hits} == set(groups)

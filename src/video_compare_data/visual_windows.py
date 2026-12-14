"""Shared per-query search and spatial verification for short video windows."""

from __future__ import annotations

import math
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from itertools import pairwise
from pathlib import Path
from statistics import median

from .sscd import DecodedFrames
from .video_panels import detect_video_panels
from .visual_rescue import QUERY_FPS, REFERENCE_FPS, sampled_images, track_hit


def _bounds(frame):
    import cv2
    import numpy as np

    # Borders can appear or disappear at a cut. A clip-wide rectangle would
    # either discard part of a full-screen shot or leave most of an inset black.
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    mask = gray > 16
    rows, cols = (np.flatnonzero(mask.mean(axis=axis) > 0.025) for axis in (1, 0))
    if min(len(rows), len(cols)) < 20:
        return 0, 0, gray.shape[1], gray.shape[0]
    x, y = int(cols[0]), int(rows[0])
    w, h = int(cols[-1]) + 1 - x, int(rows[-1]) + 1 - y
    if w * h > gray.size * 0.9:
        return 0, 0, gray.shape[1], gray.shape[0]
    return x, y, w, h


def _single_matte(boxes, side, panels):
    # The panel detector can label the only visible picture as an overlay
    # on its own black canvas. Every frame must agree on all four edges.
    if len(panels.regions) != 2 or panels.regions[0] != (
        0,
        0,
        panels.width,
        panels.height,
    ):
        return False
    x, y, w, h = panels.regions[1]
    edges = (
        x / panels.width,
        y / panels.height,
        (x + w) / panels.width,
        (y + h) / panels.height,
    )
    return all(
        max(
            abs(a / side - b)
            for a, b in zip((u, v, u + width, v + height), edges, strict=True)
        )
        < 0.04
        for u, v, width, height in boxes
    )


def _covered(groups, times, checks=None):
    """Skip intermediate frames only if one clock spans the clip on both routes."""
    if len(times) < 4:
        return False
    required = {(t, "sscd") for t in times} | {
        (t, "isc21") for t in (times if checks is None else checks)
    }
    for points in groups.values():
        if len(points) < len(required):
            continue
        clocks = defaultdict(set)
        for t, r, rank, kind, similarity in points:
            if rank > 4 or similarity < (0.57 if kind == "sscd" else 0.66):
                continue
            for phase in (0, 0.5):
                clocks[phase, math.floor(r - t + phase)].add((t, kind))
        if any(required <= pairs for pairs in clocks.values()):
            return True
    return False


def _full_hash(matches, fingerprints):
    # Require one source clock reaching both ends. A stationary logo or a
    # few identical title cards should not displace a verified local match.
    times = [f["timestamp_s"] for f in fingerprints]
    if len(times) < 6 or len({f.get("dhash64") for f in fingerprints}) < 4:
        return None
    options = []
    for ref, evidence in matches.items():
        clocks = defaultdict(dict)
        for point in evidence.get("visual", ()):
            q = point["query_s"]
            dt = round(point["reference_s"] - q, 3)
            clocks[dt][q] = point
        for clock in clocks.values():
            if len(clock) < 0.8 * len(times):
                continue
            chain = [clock[t] for t in times if t in clock]
            step = (times[-1] - times[0]) / (len(times) - 1)
            if (
                chain[0]["query_s"] > times[1]
                or chain[-1]["query_s"] < times[-2]
                or any(
                    b["query_s"] - a["query_s"] > step * 3.1 for a, b in pairwise(chain)
                )
            ):
                continue
            error = median(p["distance"] for p in chain)
            if error <= 4:
                options.append((ref, chain))
    if len(options) != 1:
        return None
    return options[0]


def _collect(index, job_id, frames, fingerprints):
    import cv2
    import numpy as np

    samples = [
        ((i + 0.5) / QUERY_FPS, frame) for i, frame in frames.items() if i % 3 == 1
    ]

    def search(kind, encoder, name, subset):
        votes = defaultdict(lambda: defaultdict(list))
        side = encoder.image_size

        def vectors():
            for start in range(0, len(subset), encoder.batch_size):
                batch = subset[start : start + encoder.batch_size]
                images = [
                    cv2.resize(image, (side, side), interpolation=cv2.INTER_AREA)
                    for _, image in batch
                ]
                decoded = DecodedFrames(
                    [key for key, _ in batch], np.stack(images).tobytes()
                )
                yield from encoder.encode_decoded(
                    index.jobs_dir / job_id, decoded, query=True, upright_only=True
                )

        index._search(
            name,
            kind,
            "COSINE",
            vectors(),
            job_id,
            votes,
            collect_probes=True,
            votes_only=True,
        )
        return kind, votes

    groups = defaultdict(list)

    def merge(result):
        kind, votes = result
        for ref, by_kind in votes.items():
            for p in by_kind[kind + "_vote"]:
                groups[ref].append(
                    (p["query_s"], p["reference_s"], p["rank"], kind, p["similarity"])
                )

    with ThreadPoolExecutor(max_workers=3) as executor:
        binary = executor.submit(index._find_binary, job_id, fingerprints)
        for phase in (0, 1):
            subset = samples[phase::2]
            if not subset:
                continue
            # Sample the whole timeline before queueing dense inference.
            checks = set(
                np.linspace(0, len(subset) - 1, min(4, len(subset)), dtype=int)
            )
            first = (
                [s for i, s in enumerate(subset) if i in checks]
                if not phase
                else subset
            )
            sscd = executor.submit(
                search, "sscd", index.encoder, index.sscd_name, subset
            )
            isc = executor.submit(
                search, "isc21", index.isc21_encoder, index.isc21_name, first
            )
            merge(sscd.result())
            merge(isc.result())
            if phase:
                break
            dense = _full_hash(binary.result(), fingerprints)
            if dense:
                ref, chain = dense
                dt = chain[0]["reference_s"] - chain[0]["query_s"]
                corroborating = {
                    t
                    for t, r, rank, _, sim in groups.get(ref, ())
                    if rank <= 4 and sim >= 0.5 and abs(r - t - dt) <= 0.8
                }
                if (
                    len(corroborating) >= 2
                    and max(corroborating) - min(corroborating) >= 1
                ):
                    return {}, dense
            times = {t for t, _ in subset}
            if _covered(groups, times, {t for t, _ in first}):
                break
            rest = [s for i, s in enumerate(subset) if i not in checks]
            if rest:
                merge(search("isc21", index.isc21_encoder, index.isc21_name, rest))
            if _covered(groups, times):
                break
        for ref, matches in binary.result().items():
            for p in matches.get("visual", ()):
                if p["distance"] <= 5:
                    groups[ref].append(
                        (
                            p["query_s"],
                            p["reference_s"],
                            1,
                            "visual",
                            1 - p["distance"] / 10,
                        )
                    )
        return groups, None


def _windows(groups):
    tracks = []
    for ref, points in groups.items():
        bins = defaultdict(dict)
        for t, r, rank, route, sim in points:
            weight = (0.15 + sim) / rank**0.65
            key = (t, route)
            for shift in (0, 0.5):
                bucket = bins[shift, math.floor((r - t) / 1.5 + shift)]
                bucket[key] = max(bucket.get(key, (0,)), (weight, t, r, route))
        for bucket in bins.values():
            seeds = sorted(bucket.values(), reverse=True)
            times = {p[1] for p in seeds}
            if len(times) < 2 or max(times) - min(times) < 1:
                continue
            if len({p[2] for p in seeds}) < 2:
                continue
            score = sum(p[0] for p in seeds) * len(seeds) ** 0.4
            offset = median(p[2] - p[1] for p in seeds[:8])
            tracks.append((score, ref, offset, seeds))
    chosen = []
    for track in sorted(tracks, reverse=True):
        _, ref, offset, _ = track
        if any(t[1] == ref and abs(t[2] - offset) < 1.5 for t in chosen):
            continue
        chosen.append(track)
        if len(chosen) == 8:
            break
    return chosen


def _gray(frames):
    import cv2

    return {
        i: cv2.resize(
            cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY),
            (224, 224),
            interpolation=cv2.INTER_AREA,
        )
        for i, frame in frames.items()
    }


def _transforms(query, reference, offset, seeds, keypoints):
    from .visual_rescue import _keypoints, _registration

    # A single still or a repeated logo must not define a clock. Probe
    # independent instants and allow for quantisation on the reference grid.
    centers = list(dict.fromkeys(int(t * QUERY_FPS) for _, t, _, _ in seeds))
    slots = []
    for center in centers:
        if all(abs(center - other) >= 3 for other in slots):
            slots.append(center)
    fits = []
    descriptions = {}
    for i in slots[:5]:
        if i not in query:
            continue
        if i not in keypoints:
            keypoints[i] = _keypoints(query[i])
        predicted = round(2 * i + 0.5 + offset * REFERENCE_FPS)
        for step in (0, -2, 2, -4, 4, -6, 6, -8, 8):
            j = predicted + step
            if j not in reference:
                continue
            if j not in descriptions:
                descriptions[j] = _keypoints(reference[j])
            fit = _registration(keypoints[i], descriptions[j])
            if fit:
                fits.append((fit[0], fit[1], i))
                if fit[0] >= 10:
                    break
        if len({f[2] for f in fits}) >= 2 and max(f[0] for f in fits) >= 12:
            break
    return sorted(fits, reverse=True)


def _blocks(images):
    import numpy as np

    blocks = np.stack(images).astype(np.float32).reshape(-1, 3, 12, 3, 12)
    blocks = blocks.transpose(0, 1, 3, 2, 4).reshape(-1, 9, 144)
    blocks -= blocks.mean(axis=2, keepdims=True)
    return blocks / np.maximum(12.0, np.linalg.norm(blocks, axis=2, keepdims=True))


def _continuous(query, reference, offset, fits):
    import cv2
    import numpy as np

    if not fits:
        return []
    qs = np.array(sorted(query))
    rs = np.array(sorted(reference))
    qv = _blocks(
        [cv2.resize(query[i], (36, 36), interpolation=cv2.INTER_AREA) for i in qs]
    )
    best = []
    best_quality = 0
    seen = []
    for n, (sx, dx, sy, dy), slot in fits:
        if any(
            abs(sx - a) * 224 + abs(dx - b) + abs(sy - c) * 224 + abs(dy - d) < 4
            for a, b, c, d in seen
        ):
            continue
        seen.append((sx, dx, sy, dy))
        if len(seen) > 3:
            break
        # Fit on a textured frame, then test the same transform across the
        # entire interval, including blurred frames where SIFT has no corners.
        stride = 224 / 72
        matrix = np.float32(
            [
                [sx * stride, 0, dx + sx * (stride - 1) / 2],
                [0, sy * stride, dy + sy * (stride - 1) / 2],
            ]
        )
        rv = _blocks(
            [
                cv2.resize(
                    cv2.warpAffine(
                        reference[i],
                        matrix,
                        (72, 72),
                        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                        borderMode=cv2.BORDER_REPLICATE,
                    ),
                    (36, 36),
                    interpolation=cv2.INTER_AREA,
                )
                for i in rs
            ]
        )
        corr = np.sort(np.einsum("qbd,rbd->qrb", qv, rv), axis=2)
        sim = 0.6 * corr[:, :, 2:8].mean(axis=2) + 0.4 * corr[:, :, 5:8].mean(axis=2)
        # Relax local contrast requirements only when different instants
        # independently confirm the same crop, including its translation.
        consistent = {
            i
            for support, (a, b, c, d), i in fits
            if support >= 8
            and max(abs(sx - a) * 224, abs(sy - c) * 224, abs(dx - b), abs(dy - d)) < 5
        }
        confirmed = len(consistent) >= 2 and n >= 12
        # Offset is measured at frame centres; the reference has twice the sample rate.
        base = round(offset * REFERENCE_FPS + 0.5)
        for dt in range(base - 12, base + 13):
            js = qs * 2 + dt - rs[0]
            valid = (js >= 0) & (js < len(rs))
            pos = np.arange(len(js))
            raw = sim[pos, js.clip(0, len(rs) - 1)]
            scores = np.maximum.reduce(
                [raw]
                + [sim[pos, (js + d).clip(0, len(rs) - 1)] - 0.06 for d in (-1, 1)]
            )
            good = np.flatnonzero(valid & (scores >= (0.48 if confirmed else 0.58)))
            if len(good) < 6:
                continue
            for run in np.split(good, np.where(np.diff(good) > 3)[0] + 1):
                if len(run) < 6 or len(run) < 0.65 * (run[-1] - run[0] + 1):
                    continue
                if min(abs(qs[run] - slot)) > 2 or np.median(scores[run]) < (
                    0.61 if confirmed else 0.72
                ):
                    continue
                quality = float((scores[run] - 0.5).sum() + raw[run].mean())
                if quality > best_quality:
                    best_quality = quality
                    best = [
                        (
                            float(qs[i] / QUERY_FPS),
                            float((2 * qs[i] + dt - 0.5) / REFERENCE_FPS),
                            float(scores[i]),
                        )
                        for i in run
                    ]
    return best


def _explains_inset(query, reference, points, fits, panels):
    """Reject a proposed inset only when its pixels follow the background motion."""
    import cv2
    import numpy as np

    if len(panels.regions) != 2 or panels.regions[0] != (
        0,
        0,
        panels.width,
        panels.height,
    ):
        return False
    x, y, w, h = panels.regions[1]
    size = next(iter(query.values())).shape[0]
    left, top = round(size * x / panels.width), round(size * y / panels.height)
    width, height = round(size * w / panels.width), round(size * h / panels.height)
    if min(width, height) < 12:
        return False
    # A temporary picture-in-picture can be much shorter than the main track.
    # Require local agreement across the timeline, including either end.
    if len(points) < len(query) * 0.9:
        return False
    for support, (sx, dx, sy, dy), _ in fits[:3]:
        if support < 10:
            continue
        matrix = np.float32([[sx, 0, dx + sx * left], [0, sy, dy + sy * top]])
        aligned = set()
        for t, r, _ in points:
            i, j = round(t * QUERY_FPS), round(r * REFERENCE_FPS + 0.5)
            patch = query[i][top : top + height, left : left + width]
            if patch.std() < 5:
                continue
            for k in (j, j - 1, j + 1):
                if k not in reference:
                    continue
                target = cv2.warpAffine(
                    reference[k],
                    matrix,
                    (width, height),
                    flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                    borderMode=cv2.BORDER_REPLICATE,
                )
                if cv2.matchTemplate(target, patch, cv2.TM_CCOEFF_NORMED).max() >= 0.72:
                    aligned.add(i)
                    break
        if len(aligned) >= 0.85 * len(query) and all(
            b - a <= 3
            for a, b in pairwise([min(query) - 1, *sorted(aligned), max(query) + 1])
        ):
            return True
    return False


def _verify(query, path, duration, offset, seeds, keypoints, center):
    # Vector timestamps are left edges of the source sampling grid.
    offset += center
    lo = max(0, offset - 1.25)
    hi = min(duration, offset + (max(query) + 1) / QUERY_FPS + 1.25)
    reference = sampled_images(path, lo, hi, REFERENCE_FPS)
    if not reference:
        return [], reference, []
    fits = _transforms(query, reference, offset, seeds, keypoints)
    return _continuous(query, reference, offset, fits), reference, fits


def _changing(frames, canvas_area):
    import cv2
    import numpy as np

    areas = [f.shape[0] * f.shape[1] for f in frames.values()]
    if not areas:
        return False
    low, high = np.percentile(areas, [10, 90])
    if high > low * 1.2:
        return True
    # A persistent matte is better handled by the existing panel detector.
    if high < canvas_area * 0.9:
        return False
    small = np.stack(
        [cv2.resize(f, (24, 24), interpolation=cv2.INTER_AREA) for f in frames.values()]
    )
    cuts = np.flatnonzero(
        np.abs(np.diff(small.astype(np.float32), axis=0)).mean(axis=(1, 2, 3)) > 32
    )
    return len(cuts) >= 2 and cuts[-1] - cuts[0] >= QUERY_FPS


def search_windows(library, path, query, job_id):
    index = library.vector_index
    duration = query["duration_s"]
    side = 384
    frames = {}
    boxes = []
    for i, frame in sampled_images(
        path, 0, duration, QUERY_FPS, side=side, rgb=True
    ).items():
        x, y, w, h = _bounds(frame)
        boxes.append((x, y, w, h))
        frames[i] = frame[y : y + h, x : x + w]
    if not frames:
        return []
    changing = _changing(frames, side * side)
    groups, dense = _collect(index, job_id, frames, query["frames"])
    if dense:
        from .comparison import compare_reference

        ref, chain = dense
        with closing(library.connect()) as db:
            row = db.execute(
                "SELECT id,title,episode,duration_s,sampling_fps,source_hash FROM reference_video WHERE id=?",
                (ref,),
            ).fetchone()
        if not row or not row["sampling_fps"]:
            return []
        if detect_video_panels(path, duration) is not None:
            return []
        return compare_reference(
            query,
            {
                "sha256": row["source_hash"],
                "fps": row["sampling_fps"],
                "duration_s": row["duration_s"],
            },
            {k: row[k] for k in ("id", "title", "episode")},
            anchors={"visual": chain},
            text_groups=[],
        )
    tracks = _windows(groups)
    if not tracks:
        return []
    gray = _gray(frames)
    keypoints = {}
    hits = []
    with (
        closing(library.connect()) as db,
        tempfile.TemporaryDirectory(prefix="short-window-") as temp,
    ):
        for _, ref, offset, seeds in tracks:
            # Keep independent edits, but do not reopen a source for a weaker
            # clock already explained by a verified span.
            if (
                hits
                and sum(
                    not any(
                        h["query"]["start_s"] <= t < h["query"]["end_s"] for h in hits
                    )
                    for t in {s[1] for s in seeds}
                )
                < 3
            ):
                continue
            row = db.execute(
                "SELECT id,title,episode,filename,duration_s,sampling_fps FROM reference_video WHERE id=?",
                (ref,),
            ).fetchone()
            if not row or not row["sampling_fps"]:
                continue
            source = library._comparison_source(ref, row["filename"], Path(temp) / ref)
            if not source:
                continue
            pts, reference, fits = _verify(
                gray,
                source,
                row["duration_s"],
                offset,
                seeds,
                keypoints,
                0.5 / row["sampling_fps"],
            )
            if not pts or len(pts) < 9 or pts[-1][0] - pts[0][0] < 1.5:
                continue
            valid = [p for p in pts if 0 <= p[1] < row["duration_s"]]
            if len(valid) < 9:
                continue
            persistent = valid[-1][0] - valid[0][0] + 1 / QUERY_FPS >= duration * 0.85
            if not changing and not persistent:
                continue
            if persistent:
                panels = detect_video_panels(path, duration)
                if (
                    panels
                    and len(panels.regions) > 1
                    and not _single_matte(boxes, side, panels)
                    and (
                        any(f.shape[:2] != (side, side) for f in frames.values())
                        or not _explains_inset(gray, reference, valid, fits, panels)
                    )
                ):
                    return []
            hits.append(track_hit(row, valid, seeds, duration))
    return hits

from __future__ import annotations

import json
import logging
import math
import os
import sqlite3
import tempfile
from collections import Counter, defaultdict
from contextlib import ExitStack, closing
from difflib import SequenceMatcher
from functools import partial
from itertools import pairwise
from pathlib import Path
from statistics import median
from threading import BoundedSemaphore, Lock
from uuid import uuid4

from .catalog import initialize_catalog, update_series, upsert_series
from .config import AnalysisConfig
from .errors import VideoDataError
from .ffmpeg_service import FFmpegService
from .local_alignment import (
    ALIGNMENT_MARGIN_S,
    MAX_ALIGNMENT_WINDOWS,
    AlignmentWindow,
    LocalAlignment,
    weak_windows,
)
from .utils import normalize_text, now_iso
from .vector_search import (
    MAX_DHASH_DISTANCE,
    SSCD_GEOMETRY_MAX_RELAXATION,
    SSCD_SHORT_QUERY_MAX_SECONDS,
    MilvusFrameIndex,
    fingerprint_values,
)
from .video_panels import VideoPanels, detect_video_panels
from .visual_geometry import SHORT_MATCH_STEP, CropVerifier, open_video
from .visual_trace import corroborated_window, panel_support, pixels, verify_tracks

logger = logging.getLogger(__name__)


def features(manifest: dict, text_sources: frozenset[str] | None = None) -> dict:
    return {
        "sha256": manifest["source"]["sha256"],
        "duration_s": manifest["media"]["duration_s"],
        "fps": manifest["visual"]["sampling_fps"],
        "frames": [
            {key: frame.get(key) for key in ("timestamp_s", "dhash64", "mirror_dhash64", "exact_md5")}
            for frame in manifest["visual"]["frames"]
        ],
        "text": [
            {key: item.get(key) for key in ("start_s", "end_s", "text", "source")}
            for item in manifest["text_timeline"]
            if text_sources is None or item.get("source") in text_sources
        ],
    }


class ReferenceLibrary:
    def __init__(self, path: Path, vector_index: MilvusFrameIndex | None = None, *, storage=None, text_index=None,
                 prefer_hls: bool = False, text_sources: frozenset[str] | None = None):
        self.path = path
        self.vector_index = vector_index
        self.index_lock = Lock()
        self._binary_prepare_lock = Lock()
        self._binary_index_ready = False
        self._pending_binary_jobs: set[str] = set()
        # Retain the current and next episode's decoded RGB without holding one copy per worker.
        self.index_decode_slots = BoundedSemaphore(2)
        self.text_index = text_index
        self.text_sources = text_sources
        self.text_lock = Lock()
        self.storage = storage
        self.local_alignment_mode = os.getenv("SSCD_LOCAL_ALIGNMENT", "off")
        if self.local_alignment_mode not in {"off", "boundary", "weak"}:
            raise ValueError("SSCD_LOCAL_ALIGNMENT 应为 off、boundary 或 weak")
        if storage is not None:
            storage.initialize()
            if vector_index is not None:
                vector_index.resolve_source = partial(storage.materialize_job, prefer_hls=True) if prefer_hls else storage.materialize_job
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as db, db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""
                CREATE TABLE IF NOT EXISTS reference_video (
                    id TEXT PRIMARY KEY, title TEXT NOT NULL, episode TEXT NOT NULL,
                    filename TEXT NOT NULL, duration_s REAL NOT NULL, frame_count INTEGER NOT NULL,
                    text_count INTEGER NOT NULL, thumbnail TEXT, features TEXT NOT NULL
                )
            """)
            initialize_catalog(db)
            columns = {row["name"] for row in db.execute("PRAGMA table_info(reference_video)")}
            for name, definition, json_path, default in [
                ("source_hash", "TEXT NOT NULL DEFAULT ''", "$.sha256", ""),
                ("sampling_fps", "REAL NOT NULL DEFAULT 1", "$.fps", 1),
                ("text_features", "TEXT NOT NULL DEFAULT '[]'", "$.text", "[]"),
            ]:
                if name not in columns:
                    db.execute(f"ALTER TABLE reference_video ADD COLUMN {name} {definition}")
                    db.execute(
                        f"UPDATE reference_video SET {name} = COALESCE(json_extract(features, ?), ?) "
                        "WHERE json_valid(features)", (json_path, default),
                    )
            db.execute("""
                CREATE TABLE IF NOT EXISTS visual_indexed_episode (
                    index_key TEXT NOT NULL, episode_id TEXT NOT NULL,
                    PRIMARY KEY (index_key, episode_id)
                )
            """)
            db.execute("CREATE INDEX IF NOT EXISTS reference_video_source_hash_idx ON reference_video(source_hash)")

    def connect(self):
        if self.storage is not None:
            return self.storage.connect()
        db = sqlite3.connect(self.path, timeout=15)
        db.row_factory = sqlite3.Row
        return db

    def add(
        self, job_id: str, title: str | None, episode: str, manifest: dict,
        metadata: dict | None = None, cover_path: str | None = None, *,
        series_id: str | None = None, asset_id: int | None = None,
    ) -> None:
        extracted = features(manifest, self.text_sources)
        frames = manifest["visual"]["frames"]
        thumbnail = frames[len(frames) // 2].get("path") if frames else None
        with closing(self.connect()) as db, db:
            if series_id is not None:
                if not update_series(db, series_id, metadata or {}, title=title, cover_path=cover_path,
                                     cover_job_id=job_id, touch=True):
                    raise ValueError("未找到该短剧")
            else:
                if title is None:
                    raise ValueError("请填写剧名")
                series_id = upsert_series(
                    db, title, metadata or {}, cover=(job_id, cover_path) if cover_path else None,
                    timestamp=now_iso(),
                )
            series_title = db.execute("SELECT title FROM library_series WHERE id = ?", (series_id,)).fetchone()["title"]
            db.execute(
                "INSERT INTO reference_video (id, title, episode, filename, duration_s, frame_count, "
                "text_count, thumbnail, features, series_id, source_hash, sampling_fps, text_features) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (job_id, series_title, episode, manifest["source"]["filename"], extracted["duration_s"],
                 len(frames), len(extracted["text"]), thumbnail, json.dumps(extracted, ensure_ascii=False), series_id,
                 extracted["sha256"], extracted["fps"], json.dumps(extracted["text"], ensure_ascii=False)),
            )
            if self.storage is not None:
                if asset_id is None:
                    raise ValueError("入库视频缺少媒体资产")
                db.execute("UPDATE video_episodes SET asset_id = ? WHERE public_id = ?", (asset_id, job_id))
        if self.vector_index is not None:
            with self.index_lock:
                self._pending_binary_jobs.add(job_id)

    def prepare_binary_index(self) -> int:
        if self.vector_index is None or (self._binary_index_ready and not self._pending_binary_jobs):
            return 0
        with self._binary_prepare_lock:
            if not self._binary_index_ready:
                return self.sync_index(include_embeddings=False)
            with self.index_lock:
                pending = tuple(sorted(self._pending_binary_jobs))
            return sum(self.sync_index(episode_id, include_embeddings=False) for episode_id in pending)

    def sync_index(self, episode_id: str | None = None, *, rebuild: bool = False, include_embeddings: bool = True,
                   predecode: bool = False) -> int:
        if self.vector_index is None:
            return 0
        index = self.vector_index
        if predecode and episode_id and include_embeddings and not rebuild:
            if index.client is None:
                with self.index_lock:
                    self._initialize_visual_index()
            with self.index_decode_slots:
                source_hash, decoded = self._decode_episode(episode_id)
                return self._sync_index(episode_id, rebuild=False, include_embeddings=True,
                                        source_hash=source_hash, decoded=decoded)
        return self._sync_index(episode_id, rebuild=rebuild, include_embeddings=include_embeddings)

    def _initialize_visual_index(self):
        index = self.vector_index
        if index.initialize() and index.created_keys:
            if index.binary_key in index.created_keys:
                self._binary_index_ready = False
            with closing(self.connect()) as db, db:
                for key in index.created_keys:
                    db.execute("DELETE FROM visual_indexed_episode WHERE index_key = ?", (key,))

    def _decode_episode(self, episode_id):
        index = self.vector_index
        with closing(self.connect()) as db:
            row = db.execute("SELECT filename, features FROM reference_video WHERE id = ?", (episode_id,)).fetchone()
            if row is None:
                return None, {}
            indexed = {item["index_key"] for item in db.execute(
                "SELECT index_key FROM visual_indexed_episode WHERE episode_id = ?", (episode_id,),
            )}
        payload = json.loads(row["features"])
        models = ((index.key, index.encoder), (index.isc21_key, index.isc21_encoder))
        samples = {
            key: index.decode_reference(encoder, episode_id, row["filename"], payload)
            for key, encoder in models if encoder is not None and key not in indexed
        }
        return payload["sha256"], samples

    def _sync_index(self, episode_id, *, rebuild, include_embeddings, source_hash=None, decoded=None):
        index = self.vector_index
        with self.index_lock:
            self._initialize_visual_index()
            targets = [(index.binary_key, None)]
            if include_embeddings and index.sscd_name:
                targets.append((index.key, index.add_embeddings))
            if include_embeddings and isinstance(getattr(index, "isc21_name", None), str):
                targets.append((index.isc21_key, index.add_isc21_embeddings))
            updated = set()
            with closing(self.connect()) as reader, closing(self.connect()) as writer:
                if rebuild:
                    self._binary_index_ready = False
                    with writer:
                        for key, _ in targets:
                            writer.execute("DELETE FROM visual_indexed_episode WHERE index_key = ?", (key,))
                asset_column = ", (SELECT asset_id FROM video_episodes WHERE public_id = r.id) AS asset_id" if self.storage else ""
                sql = f"""
                    SELECT r.id, r.filename, r.features{asset_column} FROM reference_video r
                    WHERE NOT EXISTS (
                        SELECT 1 FROM visual_indexed_episode i WHERE i.episode_id = r.id AND i.index_key = ?
                    )
                """
                if episode_id:
                    sql += " AND r.id = ?"
                for key, add_embeddings in targets:
                    args = (key, episode_id) if episode_id else (key,)
                    for row in reader.execute(sql, args):
                        asset = {"asset_id": row["asset_id"]} if self.storage else {}
                        payload = json.loads(row["features"])
                        if add_embeddings is not None:
                            if decoded is not None and key in decoded and payload["sha256"] == source_hash:
                                asset["decoded"] = decoded[key]
                            if not add_embeddings(row["id"], row["filename"], payload, **asset) and payload["frames"]:
                                continue
                        else:
                            index.add_binary(row["id"], payload, **asset)
                        with writer:
                            insert = "INSERT IGNORE INTO" if self.storage else "INSERT OR IGNORE INTO"
                            writer.execute(insert + " visual_indexed_episode VALUES (?, ?)", (key, row["id"]))
                        updated.add(row["id"])
                    if add_embeddings is None:
                        if episode_id is None:
                            self._pending_binary_jobs.clear()
                            self._binary_index_ready = True
                        else:
                            self._pending_binary_jobs.discard(episode_id)
            return len(updated)

    def list(self) -> list[dict]:
        with closing(self.connect()) as db:
            return [dict(row) for row in db.execute(
                "SELECT id, title, episode, duration_s, frame_count, text_count, thumbnail, series_id "
                "FROM reference_video ORDER BY title, episode, id"
            )]

    def sync_text_index(self, episode_id: str | None = None):
        """Rebuild the derived dialogue index for reference episodes missing this model version."""
        index = self.text_index
        if index is None:
            return 0, True
        updated = 0
        with self.text_lock, closing(self.connect()) as db:
            semantic = index.prepare()
            semantic_ready = semantic
            versions = index.versions()
            if episode_id:
                ids = db.execute("SELECT id FROM reference_video WHERE id = ?", (episode_id,))
            else:
                ids = db.execute("SELECT id FROM reference_video")
            for item in ids:
                ref = item["id"]
                if index.is_current(versions.get(ref), semantic):
                    continue
                row = db.execute("SELECT text_features FROM reference_video WHERE id = ?", (ref,)).fetchone()
                if index.replace(ref, json.loads(row["text_features"] or "[]"), semantic=semantic):
                    updated += 1
                else:
                    semantic_ready = False
        return updated, semantic_ready

    def compare(self, manifest: dict, job_id: str, *, audit_lexical: bool = False,
                video_path: Path | None = None, visual_only: bool = False) -> dict:
        query = features(manifest, self.text_sources)
        filename = manifest["source"]["filename"]
        if video_path is not None:
            query["source_path"] = video_path
            query["background_candidates"] = set()
        if visual_only:
            query["text"] = []
        elif self.text_index is not None:
            query["text"] = self.text_index.recover_subtitles(job_id, query["text"])
        report = None
        if video_path is not None and query["frames"] and not audit_lexical:
            if visual_only and self.vector_index is not None and 2 <= query["duration_s"] <= SSCD_SHORT_QUERY_MAX_SECONDS:
                try:
                    report = self._compare_windows(query, job_id, video_path)
                except Exception:
                    logger.warning("短视频窗口检索失败，继续常规查重 job=%s", job_id, exc_info=True)
                if report is not None:
                    return report
            try:
                panels = detect_video_panels(video_path, query["duration_s"])
                if panels is not None:
                    report = self._compare_panels(query, job_id, filename, video_path, panels)
            except ImportError:
                pass
            except (OSError, VideoDataError):
                logger.warning("拼屏分窗失败，继续整帧查重 job=%s", job_id, exc_info=True)
                report = self._compare_query(query, job_id, filename)
                report["warnings"].append("无法按子画面查重，本次已使用整帧检索。")
        if report is None:
            report = self._compare_query(query, job_id, filename, audit_lexical=audit_lexical)
        if video_path is not None and not audit_lexical and self.vector_index is not None:
            from .visual_rescue import repair_short_matches

            try:
                additions = repair_short_matches(self, query, video_path, report)
            except Exception:
                logger.exception("短镜头补充核验失败 job=%s", job_id)
                report["warnings"].append("短镜头补充核验未完成，保留已有匹配。")
            else:
                if additions:
                    hits = _deduplicate_comparison_hits(report["hits"] + additions)
                    report["hits"] = _rank_visual_hits(hits)[:100]
                    report["hit_count"] = len(hits)
            if report.get("visual_models") and query["duration_s"] <= SSCD_SHORT_QUERY_MAX_SECONDS:
                from .visual_timing import refine_short_clocks

                try:
                    refine_short_clocks(self, video_path, report["hits"])
                except Exception:
                    logger.exception("短片段时间精校未完成 job=%s", job_id)
                    report["warnings"].append("短片段时间精校未完成，保留已有定位。")
        return report

    def _compare_windows(self, query, job_id, path):
        from .visual_windows import search_windows

        self.prepare_binary_index()
        index = self.vector_index
        if not index.encoder or not index.isc21_encoder or index.encoder.crop_and_fit:
            return None
        hits = search_windows(self, path, query, job_id)
        if not hits:
            return None
        with closing(self.connect()) as db:
            if query["sha256"] and db.execute(
                "SELECT id FROM reference_video WHERE source_hash = ? AND id != ? LIMIT 1",
                (query["sha256"], job_id),
            ).fetchone():
                return None
            counts = self._visual_counts(db, job_id)
        return self._report(job_id, counts, _deduplicate_comparison_hits(hits), "milvus", ["sscd", "isc21"], "none", [])

    def _compare_panels(self, query, job_id, filename, video_path: Path, panels: VideoPanels) -> dict:
        ffmpeg = FFmpegService(AnalysisConfig.from_env())
        regions = [
            {"id": i, "x": x, "y": y, "width": width, "height": height,
             "frame_width": panels.width, "frame_height": panels.height}
            for i, (x, y, width, height) in enumerate(panels.regions, 1)
        ]
        hits = []
        warnings = []
        searched_models = []
        report = None
        with tempfile.TemporaryDirectory(prefix="video-panels-") as scratch:
            workspace = Path(scratch)
            whole = (0, 0, panels.width // 2 * 2, panels.height // 2 * 2)
            crops = [rect for rect in panels.regions if rect != whole]
            files = dict(zip(crops, ffmpeg.crop_panels(video_path, workspace, crops))) if crops else {}
            for region, rect in zip(regions, panels.regions):
                clip = files.get(rect, video_path)
                try:
                    frames = query["frames"]
                    if rect != whole:
                        frames, _ = ffmpeg.extract_analysis_frames(
                            clip, workspace / clip.stem, visual_fps=query["fps"],
                        )
                    if not frames:
                        raise VideoDataError("子画面未抽到视频帧")
                    panel_query = query | {"frames": frames, "text": [], "sha256": "", "panel_view": True}
                    if rect == whole and len(crops) == 1:
                        x,y,w,h = crops[0]
                        left,top,right,bottom = x/panels.width,y/panels.height,(x+w)/panels.width,(y+h)/panels.height
                        parts = [(0.,0.,left,1.), (right,0.,1.,1.), (0.,0.,1.,top), (0.,bottom,1.,1.)]
                        panel_query["visible_region"] = max(parts,key=lambda r:(r[2]-r[0])*(r[3]-r[1]))
                    report = self._compare_query(panel_query, job_id, filename, video_path=clip)
                except (OSError, VideoDataError):
                    logger.warning("子画面 %s 检索失败 job=%s", region["id"], job_id, exc_info=True)
                    warnings.append(f"子画面 {region['id']} 检索失败。")
                    continue
                panel_hits = _panel_hits(report["hits"])
                regions[region["id"] - 1] = region | {"hit_count": len(panel_hits)}
                warnings.extend(report["warnings"])
                searched_models.extend(report.get("visual_models", []))
                hits.extend(hit | {"query_region": region} for hit in panel_hits)
        if not hits or query["text"]:
            full = self._compare_query(query, job_id, filename)
            if not hits:
                hits = full["hits"]
            else:
                hits.extend(hit for hit in full["hits"] if "text" in hit["kinds"] and not any(
                    other["reference_video"]["id"] == hit["reference_video"]["id"] and _overlap(hit, other)
                    for other in hits if "query_region" in other
                ))
            report = full
        assert report is not None
        hits.sort(key=lambda hit: (-hit["score"], hit["query"]["start_s"], hit["reference_video"]["id"]))
        report["query_regions"] = regions
        report["warnings"] = list(dict.fromkeys(warnings + report["warnings"]))
        report["visual_models"] = list(dict.fromkeys(searched_models + report.get("visual_models", [])))
        report["hit_count"] = len(hits)
        report["hits"] = _rank_visual_hits(hits)[:100]
        return report

    @staticmethod
    def _visual_counts(db, job_id):
        scope = db.execute(
            "SELECT COUNT(*) AS episodes, COUNT(CASE WHEN frame_count != 0 THEN 1 END) AS visual_count, "
            "COUNT(CASE WHEN text_count != 0 THEN 1 END) AS text_count "
            "FROM reference_video WHERE id != ?", (job_id,),
        ).fetchone()
        return scope["episodes"], scope["visual_count"], scope["text_count"]

    def _visual_reference_rows(self, db, columns, job_id, source_hash, candidates):
        rows = {}
        if source_hash:
            rows.update((row["id"], row) for row in db.execute(
                f"SELECT {columns} FROM reference_video WHERE source_hash = ? AND id != ?", (source_hash, job_id),
            ))
        ids = sorted(candidates.keys() - rows.keys() - {job_id})
        for start in range(0, len(ids), 500):
            batch = ids[start:start + 500]
            slots = ",".join("?" for _ in batch)
            rows.update((row["id"], row) for row in db.execute(
                f"SELECT {columns} FROM reference_video WHERE id IN ({slots})", batch,
            ))
        return [rows[episode] for episode in sorted(rows)]

    def _compare_query(self, query: dict, job_id: str, filename: str, *, audit_lexical: bool = False,
                       video_path: Path | None = None) -> dict:
        candidates = None
        query_embeddings = [] if (
            video_path is None and self.local_alignment_mode != "off"
            and query["duration_s"] <= SSCD_SHORT_QUERY_MAX_SECONDS
        ) else None
        source_path = video_path or query.get("source_path")
        media = {"video_path": source_path} if source_path is not None else {}
        warnings = []
        searched_models: list[str] = []
        text_audit = {} if audit_lexical else None
        if audit_lexical and (self.text_index is None or self.text_index.mysql_index is None):
            raise ValueError("对比字面检索需要配置 SQLite FTS5 与 MySQL ngram")
        if self.vector_index is not None and query["frames"]:
            try:
                self.prepare_binary_index()
                alignment = {"query_embeddings": query_embeddings} if query_embeddings is not None else {}
                candidates = self.vector_index.find(
                    job_id, filename, query, warnings=warnings, searched_models=searched_models, **alignment, **media,
                )
            except Exception:
                logger.exception("Milvus 检索失败，回退到本地 dHash")
                warnings.append("Milvus 或 SSCD 暂不可用，本次已使用本地 dHash 比对。")
        descriptor_kinds = ("sscd", "isc21") if "isc21" in searched_models else ("sscd",)
        traced = []
        corroborated = False
        pixel_checked = False
        weak_panel = False
        panel = query.get("panel_view", False)
        if candidates and query["duration_s"] <= SSCD_SHORT_QUERY_MAX_SECONDS and any(
            route.endswith("_vote") for routes in candidates.values() for route in routes
        ):
            # The residual comparison requires a mostly unmodified background.
            # Reuse upright neighbours to avoid decoding every cropped reference twice.
            if "background_candidates" in query and (not panel or query.get("visible_region")):
                for ref, routes in candidates.items():
                    support = {p["query_s"] for kind, minimum in (("sscd", .46), ("isc21", .57))
                               for p in routes.get(kind + "_vote", ())
                               if p["rank"] <= 4 and p["similarity"] >= minimum}
                    if len(support) >= max(2, math.ceil(query["duration_s"] * .25)):
                        query["background_candidates"].add(ref)
            corroborated = corroborated_window(candidates, query["duration_s"], query["fps"])
            if not corroborated:
                try:
                    with tempfile.TemporaryDirectory(prefix="pixel-trace-") as temporary, closing(self.connect()) as db:
                        scratch = Path(temporary)
                        source = source_path or self._comparison_source(job_id, filename, scratch / "query")
                        if source is not None:
                            duration = query["duration_s"]
                            thumbnails = pixels(source, 0, duration)
                            traced = verify_tracks(self, db, source, scratch, candidates, duration,
                                                   budget=2 if panel else 3, query_frames=thumbnails, region=query.get("visible_region"))
                            pixel_checked = True
                            coverage = [(h["query"]["start_s"], h["query"]["end_s"]) for h in traced]
                            if not any(b-a >= .75*duration for a,b in coverage):
                                weak_panel = bool(panel and not traced and not panel_support(candidates))
                                extra = self.vector_index.crop_votes(source, job_id, duration, coverage, candidates, query["fps"],
                                                                     sparse_panel=weak_panel)
                                if weak_panel and panel_support(extra):
                                    weak_panel = False
                                traced.extend(verify_tracks(self, db, source, scratch, extra, duration,
                                                            previous=traced, budget=1 if weak_panel else (3 if panel else 10), query_frames=thumbnails, region=query.get("visible_region")))
                except Exception:
                    logger.warning("无法核验候选原片 job=%s", job_id, exc_info=True)
            candidates = {ref: {k: pts for k, pts in routes.items() if not k.endswith("_vote")}
                          for ref, routes in candidates.items() if any(not k.endswith("_vote") for k in routes)}
        full_trace = any(hit["query"]["end_s"] - hit["query"]["start_s"] >= .85 * query["duration_s"] for hit in traced)
        if candidates is not None and not (full_trace or corroborated or weak_panel):
            for kind in descriptor_kinds:
                try:
                    for ref, points in self._verify_crop_candidates(
                        job_id, filename, query, candidates, kind=kind, **({"limit": 1 if panel else 2} if pixel_checked else {}), **media,
                    ).items():
                        candidates[ref].setdefault(kind, []).extend(points)
                except Exception:
                    logger.exception("%s 画面几何验证不可用", kind)
                    warnings.append(f"{kind.upper()} 画面几何验证不可用，保留召回结果。")
        text_candidates = None
        text_backend = "direct" if query["text"] else "none"
        if self.text_index is not None and query["text"]:
            try:
                _, semantic_ready = self.sync_text_index()
                mysql = self.text_index.lexical_backend == "mysql_ngram" and not audit_lexical
                if mysql:
                    try:
                        self.text_index.sync_mysql()
                    except Exception:
                        logger.exception("MySQL ngram 索引未准备就绪，回退到 FTS5")
                        warnings.append("MySQL ngram 索引未准备就绪，字面检索使用 FTS5。")
                        mysql = False
                raw_pairs, text_backend, text_warnings = self.text_index.find(
                    query["text"], job_id, semantic=semantic_ready, mysql=mysql, audit=text_audit,
                )
                if not semantic_ready and text_backend != "none":
                    warnings.append("部分参考对白的 BGE 索引未完成，本次仅使用字面检索。")
                warnings.extend(text_warnings)
                text_candidates = {ref: _group_text_pairs(pairs) for ref, pairs in raw_pairs.items()}
            except Exception:
                if audit_lexical:
                    raise
                logger.exception("文字索引检索失败，回退到本地文字比对")
                text_backend = "direct"
                warnings.append("文字索引暂不可用，本次已使用本地文字比对。")
        hits = list(traced)
        shadow_hits = []
        shadow_groups = {ref: _group_text_pairs(pairs)
                         for ref, pairs in text_audit.pop("mysql_pairs", {}).items()} if audit_lexical else {}
        total = visual = text = 0
        columns = "id, title, episode, duration_s, frame_count, text_count"
        columns += ", features" if candidates is None else ", source_hash, sampling_fps"
        load_text = bool(query["text"]) and text_candidates is None
        if candidates is not None and load_text:
            columns += ", text_features"
        visual_candidates_only = candidates is not None and not query["text"] and not audit_lexical
        with closing(self.connect()) as db, db:
            if visual_candidates_only:
                if self.storage is None:
                    db.execute("BEGIN")
                total, visual, text = self._visual_counts(db, job_id)
                rows = self._visual_reference_rows(db, columns, job_id, query["sha256"], candidates)
            else:
                rows = db.execute(f"SELECT {columns} FROM reference_video WHERE id != ? ORDER BY id", (job_id,))
            for row in rows:
                reference = json.loads(row["features"]) if candidates is None else {
                    "sha256": row["source_hash"], "duration_s": row["duration_s"],
                    "fps": row["sampling_fps"],
                    "text": json.loads(row["text_features"] or "[]") if load_text and row["text_count"] else [],
                }
                if self.text_sources is not None:
                    reference["text"] = [cue for cue in reference["text"] if cue.get("source") in self.text_sources]
                if not visual_candidates_only:
                    total += 1
                    visual += bool(row["frame_count"])
                    text += bool(row["text_count"])
                descriptor = {key: row[key] for key in ("id", "title", "episode")}
                anchors = None if candidates is None else candidates.get(row["id"], {})
                text_groups = [] if visual_candidates_only else (
                    text_candidates.get(row["id"], []) if text_candidates is not None else None
                )
                hits.extend(compare_reference(query, reference, descriptor, anchors=anchors, text_groups=text_groups))
                if audit_lexical:
                    shadow_hits.extend(compare_reference(query, reference, descriptor, anchors=anchors,
                                                        text_groups=shadow_groups.get(row["id"], [])))
        if candidates is not None and (not hits or (audit_lexical and not shadow_hits)) and not (pixel_checked and panel):
            fallback_hits = []
            for kind in descriptor_kinds:
                try:
                    verified = self._verify_crop_candidates(
                        job_id, filename, query, candidates, kind=kind, adaptive=True, **({"limit": 1 if panel else 2} if pixel_checked else {}), **media,
                    )
                except Exception:
                    logger.exception("%s 画面几何兜底验证不可用", kind)
                    warnings.append(f"{kind.upper()} 画面几何兜底验证不可用。")
                    continue
                if not verified:
                    continue
                with closing(self.connect()) as db:
                    for ref, points in verified.items():
                        row = db.execute(
                            "SELECT id, title, episode, duration_s, source_hash, sampling_fps "
                            "FROM reference_video WHERE id = ?", (ref,),
                        ).fetchone()
                        if row is not None:
                            reference = {"sha256": row["source_hash"], "duration_s": row["duration_s"],
                                         "fps": row["sampling_fps"]}
                            descriptor = {key: row[key] for key in ("id", "title", "episode")}
                            fallback_hits.extend(compare_reference(query, reference, descriptor,
                                                                   anchors={kind: points}, text_groups=[]))
            if not hits:
                hits = fallback_hits
            if audit_lexical and not shadow_hits:
                shadow_hits = fallback_hits
        if candidates is not None:
            if query_embeddings:
                try:
                    hits = self._align_local_candidates(query, candidates, hits, query_embeddings)
                    if audit_lexical:
                        shadow_hits = self._align_local_candidates(query, candidates, shadow_hits, query_embeddings)
                except Exception:
                    logger.exception("局部时间对齐不可用")
                    warnings.append("局部时间对齐不可用，保留原有匹配。")
            try:
                verification = {"budget": 1 if panel else 4} if pixel_checked else {}
                supplementary = [] if weak_panel else self._supplement_short_matches(job_id, filename, query, candidates, hits,
                                                               **media, **verification)
            except Exception:
                logger.exception("短片段几何验证不可用")
                warnings.append("短片段几何验证不可用。")
            else:
                hits.extend(supplementary)
                if audit_lexical and shadow_hits is not hits:
                    shadow_hits.extend(supplementary)

        for hit in hits + shadow_hits:
            hit.pop("pre_alignment_coverage", None)
        hits = _deduplicate_comparison_hits(hits)
        report = self._report(job_id, (total, visual, text), hits, "milvus" if candidates is not None else "sqlite",
                              searched_models, text_backend, warnings)
        if audit_lexical:
            report["lexical_audit"] = _lexical_audit(text_audit.get("cues", []), hits,
                                                    _deduplicate_comparison_hits(shadow_hits))
        return report

    @staticmethod
    def _report(job_id, counts, hits, backend, searched_models, text_backend, warnings):
        total, visual, text = counts
        return {
            "schema_version": "1.0",
            "job_id": job_id,
            "revision": uuid4().hex,
            "status": "completed" if total else "empty_library",
            "scope": {"episodes": total, "visual": visual, "text": text},
            "hit_count": len(hits),
            "hits": _rank_visual_hits(hits)[:100],
            "visual_backend": backend,
            "visual_models": searched_models,
            "text_backend": text_backend,
            "bge_vector_store": "milvus" if text_backend.endswith("+bge") else None,
            "warnings": warnings,
        }

    def _align_local_candidates(self, query, candidates, hits, embeddings):
        index = self.vector_index
        step = index.encoder.frame_stride / query["fps"]
        alignment = LocalAlignment(embeddings, step, index.embedding_window)
        minimum = max(.30, index.sscd_candidate_score - .06)
        visual_hits = [hit for hit in hits if hit["anchors"] and
                       set(hit["kinds"]) & {"sscd", "visual", "mirror"} and "identical" not in hit["kinds"]]
        visual_hits.sort(key=lambda hit: (-hit["score"], hit["query"]["start_s"]))
        weak = weak_windows(candidates, hits, query["duration_s"], minimum) if self.local_alignment_mode == "weak" else []
        episode_ids = {hit["reference_video"]["id"] for hit in visual_hits[:MAX_ALIGNMENT_WINDOWS]}
        episode_ids.update(window.episode_id for window in weak)
        if not episode_ids:
            return hits
        slots = ",".join("?" for _ in episode_ids)
        with closing(self.connect()) as db:
            episodes = {row["id"]: row for row in db.execute(
                f"SELECT id, title, episode, duration_s, sampling_fps FROM reference_video WHERE id IN ({slots})",
                tuple(sorted(episode_ids)),
            )}

        refined = {}
        for hit in visual_hits[:MAX_ALIGNMENT_WINDOWS]:
            ref = hit["reference_video"]["id"]
            rate = hit.get("reference_rate", 1.0)
            offset = median(point["reference_s"] - rate * point["query_s"] for point in hit["anchors"])
            span = hit["query"]
            window = AlignmentWindow(ref, max(0, span["start_s"] - ALIGNMENT_MARGIN_S),
                                     min(query["duration_s"], span["end_s"] + ALIGNMENT_MARGIN_S), rate, offset)
            reference = episodes.get(ref)
            if reference is None:
                continue
            reference_step = index.encoder.frame_stride / reference["sampling_fps"]
            path = alignment.align(window, reference_step, minimum)
            adjusted = _alignment_hit(hit, path, window, query["duration_s"], reference, step, reference_step,
                                      index.sscd_candidate_score)
            if adjusted is not None and _overlap(hit, adjusted, minimum=.5):
                refined[id(hit)] = adjusted
        results = [refined.get(id(hit), hit) for hit in hits]
        for window in weak:
            if window.episode_id not in episodes:
                continue
            reference = episodes[window.episode_id]
            reference_step = index.encoder.frame_stride / reference["sampling_fps"]
            path = alignment.align(window, reference_step, minimum)
            extra = _alignment_hit(None, path, window, query["duration_s"], reference, step, reference_step,
                                   index.sscd_candidate_score)
            if extra is not None and not any(
                hit["reference_video"]["id"] == window.episode_id and _overlap(hit, extra, minimum=.5)
                for hit in results
            ):
                results.append(extra)
        return results

    def _verify_crop_candidates(self, job_id, filename, query, candidates, *, adaptive: bool = False,
                                video_path: Path | None = None, kind: str = "sscd", limit: int = 6):
        index = self.vector_index
        threshold = index.isc21_candidate_score if kind == "isc21" else index.sscd_candidate_score
        tracks = []
        for ref, by_kind in candidates.items():
            loose = by_kind.get(kind + "_candidate", [])
            if not loose:
                continue
            stride = loose[0].get("sample_stride", 1)
            step = stride / query["fps"]
            strong = _timed_chains(by_kind.get(kind, []), step, stagger_unit_rate=True)
            if strong and strong[0][0][-1]["query_s"] - strong[0][0][0]["query_s"] + step >= .75 * query["duration_s"]:
                continue
            adaptive_distance = None
            if adaptive:
                weak = by_kind.get(kind + "_fallback", [])
                if not weak or len({point["query_s"] for point in loose}) < 2:
                    continue
                loose = loose + weak
                adaptive_distance = round(1 - threshold, 4)
            coarse = _timed_chains(loose, step, stagger_unit_rate=True, adaptive_distance=adaptive_distance)
            if coarse:
                chain, rate = coarse[0]
                tracks.append((-len(chain), sum(p["distance"] for p in chain) / len(chain), ref, chain, rate, stride))
        verified_by_ref = {}
        if not tracks:
            return verified_by_ref

        with tempfile.TemporaryDirectory(prefix="crop-verify-") as temporary:
            workspace = Path(temporary)
            query_path = video_path or self._comparison_source(job_id, filename, workspace / "query")
            if query_path is None:
                return verified_by_ref
            with open_video(query_path) as query_video, closing(self.connect()) as db:
                verifier = CropVerifier(query_video)
                for _, _, ref, chain, rate, stride in sorted(tracks, key=lambda track: track[:3])[:limit]:
                    row = db.execute("SELECT filename FROM reference_video WHERE id = ?", (ref,)).fetchone()
                    if not row:
                        continue
                    try:
                        ref_path = self._comparison_source(ref, row["filename"], workspace / ref)
                        if ref_path is None:
                            continue
                        with open_video(ref_path) as reference_video:
                            verified = verifier.verify(reference_video, chain, rate, query_duration=query["duration_s"],
                                                       step=stride / query["fps"])
                    except OSError:
                        logger.warning("无法读取候选素材 %s 进行几何验证", ref, exc_info=True)
                        continue
                    for point in verified:
                        point["sample_stride"] = stride
                        if adaptive:
                            point["geometry_fallback"] = True
                    if verified:
                        verified_by_ref[ref] = verified
        return verified_by_ref

    def _comparison_source(self, episode_id, filename, directory):
        index = self.vector_index
        root = index.jobs_dir / episode_id
        local = root / "input" / Path(filename).name
        if local.is_file():
            return local
        return index.resolve_source(root, directory) if index.resolve_source else None

    def _supplement_short_matches(self, job_id, filename, query, candidates, existing_hits, *, video_path: Path | None = None,
                                  budget: int | None = None):
        covered = [span for hit in existing_hits if (span := _short_match_coverage(hit)) is not None]

        def accounted_for(seconds):
            return any(span["start_s"] <= seconds < span["end_s"] for span in covered)

        candidates_by_second = defaultdict(dict)
        for ref, by_kind in candidates.items():
            for kind in ("sscd", "isc21"):
                for point in by_kind.get(kind + "_probe", []):
                    seconds = point["query_s"] + SHORT_MATCH_STEP / 2
                    if accounted_for(seconds):
                        continue
                    bucket = candidates_by_second[kind, int(seconds)]
                    previous = bucket.get(ref)
                    if previous is None or previous["similarity"] < point["similarity"]:
                        bucket[ref] = point
        shortlist = [(kind, ref, point) for (kind, _), bucket in candidates_by_second.items()
                     for ref, point in sorted(bucket.items(), key=lambda item: -item[1]["similarity"])[:2]]
        if not shortlist:
            return []

        hits = []
        with tempfile.TemporaryDirectory(prefix="short-verify-") as temporary, ExitStack() as stack:
            workspace = Path(temporary)
            query_path = video_path or self._comparison_source(job_id, filename, workspace / "query")
            if query_path is None:
                return []
            verifier = CropVerifier(stack.enter_context(open_video(query_path)))
            db = stack.enter_context(closing(self.connect()))
            opened = {}
            attempted = set()
            for kind, ref, point in sorted(shortlist, key=lambda item: -item[2]["similarity"]):
                if accounted_for(point["query_s"] + SHORT_MATCH_STEP / 2):
                    continue
                if budget is not None:
                    key = (ref, round(point["reference_s"]-point["query_s"]), int(point["query_s"]))
                    if key in attempted:
                        continue
                    if len(attempted) >= budget:
                        break
                    attempted.add(key)
                if ref not in opened:
                    opened[ref] = None
                    row = db.execute("SELECT id, title, episode, filename, duration_s, source_hash, sampling_fps "
                                     "FROM reference_video WHERE id = ?", (ref,)).fetchone()
                    if row is not None:
                        try:
                            path = self._comparison_source(ref, row["filename"], workspace / ref)
                            if path is not None:
                                opened[ref] = row, stack.enter_context(open_video(path)), {}
                        except OSError as exc:
                            logger.info("跳过不可读取的短片段候选素材 %s: %s", ref, exc)
                if opened[ref] is None:
                    continue
                row, video, reference_features = opened[ref]
                points = verifier.verify_short_match(video, point, query["duration_s"], reference_features)
                if not points:
                    continue
                for frame in points:
                    frame["sample_stride"] = query["fps"] * SHORT_MATCH_STEP
                reference = {"sha256": row["source_hash"], "duration_s": row["duration_s"], "fps": row["sampling_fps"]}
                descriptor = {key: row[key] for key in ("id", "title", "episode")}
                matches = compare_reference(query, reference, descriptor, anchors={kind: points}, text_groups=[])
                if matches:
                    match = matches[0]
                    match["score"] = _score_short_match(match["score"], match["anchor_count"])
                    match["route_scores"] = {kind: match["score"]}
                    hits.append(match)
                    covered.append(match["query"])
        return hits


def _lexical_audit(cues, fts_hits, mysql_hits):
    def metrics(field):
        totals = {"fts5": 0, "mysql_ngram": 0, "common": 0, "different_cues": 0}
        for cue in cues:
            left = set(cue[field]["fts5"])
            right = set(cue[field]["mysql_ngram"])
            totals["fts5"] += len(left)
            totals["mysql_ngram"] += len(right)
            totals["common"] += len(left & right)
            totals["different_cues"] += left != right
        return totals

    def comparable(hits, backend):
        # Only the lexical source label changes when the evidence and its score are the same.
        result = []
        for hit in hits:
            pairs = []
            for pair in hit["pairs"]:
                retrieval = {("lexical" if key == backend else key): score
                             for key, score in pair.get("retrieval", {}).items()}
                pairs.append(pair | {"retrieval": retrieval})
            result.append(hit | {"pairs": pairs})
        return result

    def times(hits):
        def ranges(item):
            return tuple(item[side][key] for side in ("query", "reference") for key in ("start_s", "end_s"))

        return [(hit["reference_video"]["id"], ranges(hit), [ranges(pair) for pair in hit["pairs"]]) for hit in hits]

    return {
        "cue_count": len(cues),
        "candidates": metrics("candidates"),
        "lexical_matches": metrics("lexical_matches"),
        "candidate_order_differences": sum(cue["candidates"]["fts5"] != cue["candidates"]["mysql_ngram"] for cue in cues),
        "final_hit_counts": {"fts5": len(fts_hits), "mysql_ngram": len(mysql_hits)},
        "final_times_equal": times(fts_hits) == times(mysql_hits),
        "final_hits_equal": comparable(fts_hits, "fts5") == comparable(mysql_hits, "mysql_ngram"),
        "mysql_ngram_hits": mysql_hits[:100],
        "cue_differences": [cue for cue in cues if any(cue[field]["fts5"] != cue[field]["mysql_ngram"]
                            for field in ("candidates", "lexical_matches"))],
    }


def _visual_anchors(query: dict, reference: dict, mirrored: bool) -> list[dict]:
    key = "mirror_dhash64" if mirrored else "dhash64"
    step = max(1 / query["fps"], 1 / reference["fps"])
    right = [(frame, int.from_bytes(value, "big"))
             for frame, value in fingerprint_values(reference["frames"], "dhash64")]

    def pairs():
        for q, value in fingerprint_values(query["frames"], key):
            q_hash = int.from_bytes(value, "big")
            for r, r_hash in right:
                distance = (q_hash ^ r_hash).bit_count()
                if not mirrored and q.get("exact_md5") and q["exact_md5"] == r.get("exact_md5"):
                    distance = 0
                if distance <= MAX_DHASH_DISTANCE:
                    yield {"query_s": q["timestamp_s"], "reference_s": r["timestamp_s"],
                           "distance": distance, "mirrored": mirrored}

    return sorted(_chains_for_rate(pairs(), step, 1), key=lambda group: (
        -len(group), sum(item["distance"] for item in group),
    ))[:12]


def _chains_for_rate(anchors, step: float, rate: float, shift: float = 0, *, geometry: bool = False):
    offsets: dict[int, dict[float, dict]] = defaultdict(dict)
    tolerance = step * max(1, rate)
    bucket_width = tolerance * 1.5 if geometry else tolerance
    for anchor in anchors:
        q, r = anchor["query_s"], anchor["reference_s"]
        bucket = offsets[round((r - q * rate) / bucket_width + shift)]
        previous = bucket.get(q)
        if previous is None or anchor["distance"] < previous["distance"]:
            bucket[q] = anchor
    chains = []
    for bucket in offsets.values():
        chain: list[dict] = []
        for anchor in sorted(bucket.values(), key=lambda item: item["query_s"]):
            if chain:
                q_gap = anchor["query_s"] - chain[-1]["query_s"]
                r_gap = anchor["reference_s"] - chain[-1]["reference_s"]
                # Geometric matches are verified frame pairs, but the seek window can move them off the sampling grid.
                aligned = abs(r_gap - q_gap * rate) <= tolerance if geometry else r_gap <= tolerance * 3.1
                if not (0 < q_gap <= step * 3.1 and r_gap > 0 and aligned):
                    if len(chain) >= 3:
                        chains.append(chain)
                    chain = []
            chain.append(anchor)
        if len(chain) >= 3:
            chains.append(chain)
    return chains


def _is_adaptive_geometry_chain(chain, standard_distance: float) -> bool:
    supported = sorted(point["distance"] for point in chain if not point.get("geometry_fallback"))
    if len(supported) < 2 or len(supported) == len(chain):
        return False
    # Limit the relaxation by the weaker of the two supporting scores.
    relaxation = min(SSCD_GEOMETRY_MAX_RELAXATION, (standard_distance - supported[1]) * 2 / 3)
    return max(point["distance"] for point in chain) <= standard_distance + relaxation


def _timed_chains(anchors: list[dict], step: float, *, stagger_unit_rate: bool = False, geometry: bool = False,
                  adaptive_distance: float | None = None):
    # Rotation queries may return the same pair several times. Keep its best distance.
    pairs = {}
    for anchor in sorted(anchors, key=lambda row: row["distance"]):
        pairs.setdefault((anchor["query_s"], anchor["reference_s"]), anchor)
    if len({q for q, _ in pairs}) < 3:
        return []
    ranked = {}
    rates = [1.0] + [value / 20 for value in range(10, 51) if value != 20]
    for rate in rates:
        shifts = (0, .25, .5, .75) if geometry else ((0,) if rate == 1 and not stagger_unit_rate else (0, .5))
        for shift in shifts:
            for chain in _chains_for_rate(pairs.values(), step, rate, shift, geometry=geometry):
                if adaptive_distance is not None and not _is_adaptive_geometry_chain(chain, adaptive_distance):
                    continue
                offsets = [point["reference_s"] - rate * point["query_s"] for point in chain]
                midpoint = median(offsets)
                error = sum(abs(value - midpoint) for value in offsets)
                key = tuple((point["query_s"], point["reference_s"]) for point in chain)
                rank = (-len(chain), sum(row["distance"] for row in chain), round(error, 6), abs(rate - 1))
                if key not in ranked or rank < ranked[key][0]:
                    ranked[key] = (rank, chain, rate)
    return [(chain, rate) for _, chain, rate in sorted(ranked.values(), key=lambda item: item[0])[:12]]


def _text_matches(query: dict, reference: dict) -> list[list[dict]]:
    def segments(payload):
        seen = set()
        for item in payload["text"]:
            text = normalize_text(item["text"])
            key = (round(item["start_s"] / 2), text)
            if len(text) >= 7 and key not in seen:
                seen.add(key)
                yield item, text[:500]

    def shingles(text):
        return {text[i:i + 3] for i in range(len(text) - 2)}

    lookup: dict[str, set[int]] = defaultdict(set)
    right = list(segments(reference))
    for index, (_, text) in enumerate(right):
        for token in shingles(text):
            lookup[token].add(index)
    pairs = []
    for q, q_text in segments(query):
        candidates: Counter[int] = Counter()
        for token in shingles(q_text):
            candidates.update(lookup[token])
        for index, shared in candidates.most_common(30):
            if shared < 3:
                break
            r, r_text = right[index]
            score = SequenceMatcher(None, q_text, r_text, autojunk=False).ratio()
            if score < .76:
                continue
            pairs.append({
                "query": q, "reference": r, "similarity": round(score, 3),
            })

    return _group_text_pairs(pairs)


def _group_text_pairs(pairs: list[dict]) -> list[list[dict]]:
    groups = {}
    # Two bucket origins keep close offsets together when they straddle a boundary.
    for shift in (0, 3):
        by_offset = defaultdict(list)
        for pair in pairs:
            offset = pair["reference"]["start_s"] - pair["query"]["start_s"]
            by_offset[math.floor((offset + shift) / 6)].append(pair)
        for bucket in by_offset.values():
            chains = [[]]
            for pair in sorted(bucket, key=lambda item: (item["query"]["start_s"], -item["similarity"])):
                chain = chains[-1]
                if chain:
                    gaps = [pair[side]["start_s"] - chain[-1][side]["start_s"] for side in ("query", "reference")]
                    if min(gaps) < .35:
                        continue
                    if max(gaps) > 28:
                        chain = []
                        chains.append(chain)
                chain.append(pair)
            for chain in chains:
                first = chain[0]
                # A single cue is strong enough only with very close wording.
                retrieval = first.get("retrieval", {"fts5": first["similarity"]})
                lexical = max(retrieval.get("fts5", 0), retrieval.get("mysql_ngram", 0))
                if len(chain) == 1 and (
                    lexical < .9 or min(len(normalize_text(first[side]["text"])) for side in ("query", "reference")) < 16
                ):
                    continue
                if all(p.get("retrieval", {}).keys() == {"bge"} for p in chain) and any(
                    len({normalize_text(p[side]["text"]) for p in chain}) < 2 for side in ("query", "reference")
                ):
                    continue
                signature = tuple((p["query"]["start_s"], p["reference"]["start_s"]) for p in chain)
                groups[signature] = chain
    return list(groups.values())


def _span(start: float, end: float, duration: float) -> dict:
    return {"start_s": round(max(0, start), 3), "end_s": round(min(end, duration), 3)}


def _short_match_coverage(hit):
    if "pre_alignment_coverage" in hit:
        return hit["pre_alignment_coverage"]
    if hit.get("local_alignment") == "weak":
        return None
    if "identical" in hit["kinds"] or (abs(hit.get("reference_rate", 1) - 1) <= .1 and
            ({"sscd", "isc21"} & set(hit["kinds"]) or
             (hit["anchors"] and median(p["distance"] for p in hit["anchors"]) <= 3))):
        return hit["query"]
    return None


def _panel_hits(hits):
    strong = [hit for hit in hits if hit["anchor_count"] >= 6 and _short_match_coverage(hit) is not None]
    return [
        hit for hit in hits if not (
            set(hit["kinds"]) <= {"visual", "mirror"} and hit["anchors"]
            and median(point["distance"] for point in hit["anchors"]) > 3
            and any(candidate["reference_video"]["id"] != hit["reference_video"]["id"]
                    and candidate["score"] > hit["score"]
                    and candidate["query"]["start_s"] <= hit["query"]["start_s"]
                    and candidate["query"]["end_s"] >= hit["query"]["end_s"] for candidate in strong)
        )
    ]


def _alignment_hit(hit, path, window, query_duration, reference, step, reference_step, minimum):
    if not path or 1 - median(point["distance"] for point in path) < minimum:
        return None
    start, end = path[0], path[-1]
    query_span = _span(start["query_s"], end["query_s"] + step, query_duration)
    reference_span = _span(start["reference_s"], end["reference_s"] + reference_step, reference["duration_s"])
    if (hit is None and query_span["end_s"] - query_span["start_s"] < 2.0) or (
        hit is not None and abs(median(point["reference_s"] - point["query_s"] * window.rate for point in path)
                                - window.offset) > .65 * max(step * window.rate, reference_step)
    ):
        return None
    if hit is None:
        result = {
            "reference_video": {key: reference[key] for key in ("id", "title", "episode")},
            "score": min(84, round(82 + min(len(path), 12) - median(point["distance"] for point in path) * 36)),
            "kinds": ["sscd"], "pairs": [], "local_alignment": "weak",
        }
    else:
        result = hit | {"local_alignment": "boundary", "pre_alignment_coverage": _short_match_coverage(hit)}
    frames = math.floor(25 * min(60, query_span["end_s"] - query_span["start_s"],
                                 (reference_span["end_s"] - reference_span["start_s"]) / window.rate) + 1e-7)
    if frames <= 0:
        return None
    return result | {
        "query": query_span, "reference": reference_span, "reference_rate": window.rate,
        "anchors": path[:30], "anchor_count": len(path),
        "preview": {"duration_s": frames / 25, "frame_count": frames, "fps": 25},
    }


def _overlap(a: dict, b: dict, *, minimum: float = .3) -> bool:
    return all(
        min(a[side]["end_s"], b[side]["end_s"]) - max(a[side]["start_s"], b[side]["start_s"])
        > minimum * min(a[side]["end_s"] - a[side]["start_s"], b[side]["end_s"] - b[side]["start_s"])
        for side in ("query", "reference")
    )


RRF_WEIGHTS = {"sscd": 1.0, "isc21": 1.0, "dhash": 0.5}


def _route_scores(hit):
    if "route_scores" in hit:
        return hit["route_scores"]
    scores = {}
    for kind in hit.get("kinds", ()):
        route = "dhash" if kind in {"visual", "mirror"} else kind
        if route in RRF_WEIGHTS:
            scores[route] = hit["score"]
    return scores


def _merge_route_scores(existing, hit):
    scores = _route_scores(existing).copy()
    for route, score in _route_scores(hit).items():
        scores[route] = max(score, scores.get(route, score))
    existing["route_scores"] = scores


def _rank_visual_hits(hits):
    ranked = [hit | {"route_scores": _route_scores(hit), "rrf_score": 0.0} for hit in hits]
    for route, weight in RRF_WEIGHTS.items():
        candidates = [hit for hit in ranked if route in hit["route_scores"]]
        candidates.sort(key=lambda hit: -hit["route_scores"][route])
        previous = None
        for position, hit in enumerate(candidates, 1):
            score = hit["route_scores"][route]
            if score != previous:
                rank = position
                previous = score
            hit["rrf_score"] += weight / (60 + rank)
    return sorted(ranked, key=lambda hit: ("identical" not in hit.get("kinds", ()), -hit["rrf_score"]))


def _deduplicate_comparison_hits(hits: list[dict]) -> list[dict]:
    def region_key(hit):
        region = hit.get("query_region")
        if not region:
            return None
        box = tuple(region[k] for k in ("x", "y", "width", "height"))
        width, height = region.get("frame_width"), region.get("frame_height")
        # Panel detection rounds the whole frame down to even dimensions;
        # supplemental searches may return that same view without a region.
        if width and height and box in ((0, 0, width, height), (0, 0, width // 2 * 2, height // 2 * 2)):
            return None
        return box

    def pixel_error(hit):
        distances = [a["distance"] for a in hit.get("anchors", ())
                     if a.get("metric") == "crop_correlation"]
        return median(distances) if len(distances) >= 2 else None

    def hit_order(hit):
        error = pixel_error(hit)
        return (-hit["score"], -hit["preview"]["duration_s"], hit["reference_video"]["id"],
                error if error is not None else math.inf)

    def extension(inner, outer):
        if inner["reference_video"]["id"] != outer["reference_video"]["id"]:
            return False
        if abs(inner.get("reference_rate", 1) - 1) > .1 or abs(outer.get("reference_rate", 1) - 1) > .1:
            return False
        q0, q1 = inner["query"]["start_s"], inner["query"]["end_s"]
        delta = inner["reference"]["start_s"] - q0
        if not all(outer[side]["start_s"] <= inner[side]["start_s"] + .25
                   and outer[side]["end_s"] >= inner[side]["end_s"] - .25 for side in ("query", "reference")):
            return False
        if outer["preview"]["duration_s"] <= inner["preview"]["duration_s"] + .5:
            return False
        points = sorted({p["query_s"] for p in outer.get("anchors", ())
                         if p.get("metric") == "crop_correlation" and p["distance"] <= .30
                         and abs(p["reference_s"] - p["query_s"] - delta) <= .6})
        return (len(points) >= 5 and sum(t < q0 - .25 or t >= q1 for t in points) >= 2
                and max(b-a for a, b in pairwise(points)) <= 1.5)
    by_reference = defaultdict(list)
    unique = []
    for hit in sorted(hits, key=hit_order):
        ref = hit["reference_video"]["id"], region_key(hit)
        # Independent verification passes can return a tighter window inside the same match.
        existing = next((other for other in by_reference[ref] if _overlap(hit, other, minimum=.8)), None)
        if existing is not None:
            existing_kinds = existing.get("kinds", [])
            hit_kinds = hit.get("kinds", [])
            if extension(existing, hit):
                # The extra time on both timelines has its own verified pixels.
                # Preserve the strongest route score while displaying the supported endpoints.
                replacement = dict(hit)
                _merge_route_scores(replacement, existing)
                replacement["score"] = max(existing["score"], hit["score"])
                unique[unique.index(existing)] = replacement
                by_reference[ref][by_reference[ref].index(existing)] = replacement
                existing = replacement
            else:
                _merge_route_scores(existing, hit)
            if {"sscd", "isc21"} <= (set(existing_kinds) | set(hit_kinds)):
                existing["kinds"] = list(dict.fromkeys(existing_kinds + hit_kinds))
            continue
        query = hit["query"]
        # Competing clocks for exactly the same verified pixels are alternatives.
        # Combining their reference endpoints would invent an intervening scene.
        if any(
            other["query"]["start_s"] == query["start_s"]
            and other["query"]["end_s"] == query["end_s"]
            and pixel_error(other) is not None
            and pixel_error(hit) is not None
            for other in by_reference[ref]
        ):
            continue
        # A weaker, fully covered query window adds no coverage. Keep its different alignment out of route fusion.
        if any(
            other["score"] > hit["score"]
            and other["query"]["start_s"] <= query["start_s"]
            and query["end_s"] <= other["query"]["end_s"]
            and (other["query"]["start_s"] < query["start_s"] or query["end_s"] < other["query"]["end_s"])
            for other in by_reference[ref]
        ):
            continue
        by_reference[ref].append(hit)
        unique.append(hit)
    return unique


def _score_short_match(score: int, anchor_count: int) -> int:
    # A quarter-second probe should not accrue evidence twice as fast as the regular 2 fps fingerprints.
    normalized_count = round(anchor_count * SHORT_MATCH_STEP * 2)
    return score - min(12, anchor_count) + min(12, normalized_count)


def compare_reference(
    query: dict, reference: dict, descriptor: dict, *, anchors: dict | None = None,
    text_groups: list[list[dict]] | None = None,
) -> list[dict]:
    matches: list[dict] = []
    if anchors is None:
        chains = [(kind, chain, 1, 1) for kind, mirror in (("visual", False), ("mirror", True))
                  for chain in _visual_anchors(query, reference, mirror)]
    else:
        step = max(1 / query["fps"], 1 / reference["fps"])
        chains = []
        for kind, points in anchors.items():
            if kind.endswith(("_candidate", "_fallback", "_probe")):
                continue
            stride = points[0].get("sample_stride", 1) if points else 1
            neural = kind in {"sscd", "isc21"}
            chains.extend((kind, chain, rate, stride) for chain, rate in _timed_chains(
                points, step * stride, stagger_unit_rate=neural,
            ))
            if neural:
                verified = [point for point in points if point.get("geometry_inliers")]
                chains.extend((kind, chain, rate, stride) for chain, rate in _timed_chains(
                    verified, step * stride, geometry=True,
                ))
    for kind, chain, rate, stride in chains:
        query_interval = stride / query["fps"]
        reference_interval = rate * query_interval if rate != 1 else stride / reference["fps"]
        distance = median(point["distance"] for point in chain)
        penalty = distance * 36 if kind in {"sscd", "isc21"} else distance
        matches.append({
            "query": _span(chain[0]["query_s"], chain[-1]["query_s"] + query_interval, query["duration_s"]),
            "reference": _span(chain[0]["reference_s"], chain[-1]["reference_s"] + reference_interval,
                               reference["duration_s"]),
            "anchors": chain[:30], "anchor_count": len(chain), "pairs": [], "kinds": [kind],
            "reference_rate": rate,
            "score": min(98, round(82 + min(len(chain), 12) - penalty)),
        })
    if text_groups is None:
        text_groups = _text_matches(query, reference)
    for pairs in text_groups:
        text = {
            side: _span(min(pair[side]["start_s"] for pair in pairs), max(pair[side]["end_s"] for pair in pairs), data["duration_s"])
            for side, data in (("query", query), ("reference", reference))
        }
        text.update(anchors=[], anchor_count=0, pairs=pairs[:20], kinds=["text"],
                    score=min(95, round(50 + median(pair["similarity"] for pair in pairs) * 30 + min(len(pairs), 5) * 2)))
        matches.append(text)
    if query["sha256"] and query["sha256"] == reference["sha256"]:
        matches.append({
            "query": _span(0, query["duration_s"], query["duration_s"]),
            "reference": _span(0, reference["duration_s"], reference["duration_s"]),
            "score": 100, "kinds": ["identical"], "anchors": [], "anchor_count": 0, "pairs": [],
        })

    unique: list[dict] = []
    for hit in sorted(matches, key=lambda item: -item["score"]):
        existing = next((item for item in unique if _overlap(item, hit)), None)
        if existing is not None:
            _merge_route_scores(existing, hit)
            if {"sscd", "isc21"} & set(existing["kinds"]) and {"sscd", "isc21"} & set(hit["kinds"]):
                existing["kinds"] = list(dict.fromkeys(existing["kinds"] + hit["kinds"]))
            if hit["pairs"] and not existing["pairs"]:
                existing["pairs"] = hit["pairs"]
                existing["kinds"] += ["text"] if "text" not in existing["kinds"] else []
            if hit["anchors"] and not existing["anchors"]:
                existing["anchors"] = hit["anchors"]
                existing["anchor_count"] = hit["anchor_count"]
                existing["kinds"] += hit["kinds"][:1] if hit["kinds"][0] not in existing["kinds"] else []
            if hit.get("reference_rate", 1) != 1 and "reference_rate" not in existing and "identical" not in existing["kinds"]:
                existing["query"], existing["reference"] = hit["query"], hit["reference"]
                existing["reference_rate"] = hit["reference_rate"]
            continue
        unique.append(hit)
    for hit in unique:
        query_duration = hit["query"]["end_s"] - hit["query"]["start_s"]
        reference_duration = (hit["reference"]["end_s"] - hit["reference"]["start_s"]) / hit.get("reference_rate", 1)
        frames = max(0, math.floor(25 * min(60, query_duration, reference_duration) + 1e-7))
        hit["preview"] = {"duration_s": frames / 25, "frame_count": frames, "fps": 25}
        hit["reference_video"] = descriptor
    return [hit for hit in unique if hit["preview"]["frame_count"]]

from __future__ import annotations

import json
import os
import tempfile
import time
import unittest
import wave
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from plugins.nanami_cover import cache_manager as manager, plugin, runner
from plugins.nanami_cover.cache import CoverCache
from plugins.nanami_cover.cover import CoverJob, CoverRunner, CoverSettings, SettingsStore
from plugins.nanami_cover.lyrics import sidecar_lyrics_path
from plugins.nanami_cover.player import audio_seconds


def write_wav(path: Path, seconds: int = 2) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as audio:
        audio.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
        audio.writeframes(b"\0\0" * (8000 * seconds))
    return path


class TemporaryWorkspace(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name)


class SettingsTests(TemporaryWorkspace):
    def test_defaults_validation_and_store(self):
        for values in ({}, {"artifact_retention": "garbage", "output_format": "../mp3"}):
            config = CoverSettings.from_dict(values)
            self.assertEqual(config.artifact_retention, "final_only")
            self.assertEqual(config.output_format, "wav")
        path = self.root / "settings.yaml"
        path.write_text("# preserve this comment\n", encoding="utf-8")
        store = SettingsStore(path)
        store.save({"artifact_retention": "full_project", "output_format": "FLAC"})
        self.assertEqual(store.get().artifact_retention, "full_project")
        self.assertEqual(SettingsStore(path).get().output_format, "flac")
        self.assertTrue(path.read_text(encoding="utf-8").startswith("# preserve this comment"))

    def test_settings_action_and_cache_profile(self):
        instance = plugin.NanamiCoverPlugin()
        instance._store = SettingsStore(self.root / "settings.yaml")
        catalog = plugin.svc.ReferenceCatalog((), {}, (), ())
        with (patch.object(plugin.svc, "reference_catalog", return_value=catalog),
              patch.object(plugin, "_reference_value", return_value=""),
              patch.object(instance, "_model_dirs", return_value=[]),
              patch.object(instance, "_model_status_text", return_value=""),
              patch.object(plugin, "_separator_options", return_value=[]),
              patch.object(plugin, "_dereverb_options", return_value=[])):
            instance._settings_save({"artifact_retention": "full_project", "output_format": "MP3"})
            self.assertEqual(instance._settings_values()["output_format"], "mp3")
            self.assertEqual(instance._settings_values()["artifact_retention"], "full_project")
            config = instance._store.get()
            signature = plugin._profile(config, "local", True)
            self.assertEqual(plugin._profile(replace(config, artifact_retention="final_only"), "local", True), signature)
            self.assertNotEqual(plugin._profile(replace(config, output_format="flac"), "local", True), signature)
            groups = instance._settings_schema(config, root=self.root, ref="")
        fields = next(group["fields"] for group in groups if group["id"] == "delivery")
        choices = {field["key"]: [entry["value"] for entry in field["options"]]
                   for field in fields if field["key"] in ("output_format", "artifact_retention")}
        self.assertEqual(choices, {"output_format": ["wav", "flac", "mp3"],
                                   "artifact_retention": ["final_only", "full_project"]})

    def test_cover_runner_sets_job_and_serializes_delivery_options(self):
        config = CoverSettings(character_name="测试歌手", artifact_retention="full_project", output_format="flac")
        cover = CoverRunner(lambda: config)
        callback = Mock()
        final = write_wav(self.root / "final.flac")
        with (patch.object(cover, "resolve_runner", return_value=(self.root / "python.exe", self.root)),
              patch.object(cover, "_submit_to_worker", return_value=42) as submit,
              patch.object(cover, "_read_job_output", side_effect=lambda _id, job, *_: setattr(job, "final", str(final))),
              patch("plugins.nanami_cover.cover.threading.Thread",
                    side_effect=lambda *, target, args, **_: SimpleNamespace(start=lambda: target(*args)))):
            self.assertTrue(cover.start("Song", on_done=callback, work_dir=str(self.root))[0])
        request = submit.call_args.args[3]
        job = callback.call_args.args[0]
        self.assertIsInstance(job, CoverJob)
        for key in ("output_format", "artifact_retention", "singer"):
            self.assertEqual(request[key], getattr(job, key))
        self.assertEqual((job.output_format, job.artifact_retention, job.singer), ("flac", "full_project", "测试歌手"))

    def test_cache_page_and_actions_are_registered(self):
        instance = plugin.NanamiCoverPlugin()
        register = Mock()
        code_dir = Path(plugin.__file__).parent
        instance._register_page(register, code_dir)
        page = next(call.args[0] for call in register.register_frontend_page.call_args_list
                    if call.args[0].page_id == "cover_cache")
        self.assertEqual((page.title, page.kind, page.order), ("音乐缓存", "tools", 60.5))
        self.assertTrue(Path(page.entry).is_file())
        with patch.object(instance, "_settings_schema", return_value=[]):
            instance._register_settings(register)
        actions = {action.id for action in register.register_frontend_config_page.call_args.args[0].actions}
        self.assertTrue({"skip_cover", "toggle_pause_cover", "seek_cover", "list_music_cache", "play_cached_cover",
                         "prune_cached_project", "delete_cached_song", "clear_stem_cache"} <= actions)


class RunnerTests(TemporaryWorkspace):
    def test_finalization_for_every_format_and_retention(self):
        for extension in manager.OUTPUT_FORMATS:
            for retention in ("final_only", "full_project"):
                with self.subTest(extension=extension, retention=retention):
                    job = self.root / f"{extension}-{retention}"
                    wav = write_wav(job / "final_mix.wav")
                    project = write_wav(job / "cached_stems" / "vocals.wav")
                    shifted = write_wav(job / "instrumental_shifted.wav")
                    lyrics = sidecar_lyrics_path(wav)
                    lyrics.write_text("{}", encoding="utf-8")

                    def transcode(command, **kwargs):
                        Path(command[-1]).write_bytes(b"encoded audio")
                        return SimpleNamespace(returncode=0, stderr="")

                    with (patch.object(runner, "ffmpeg_bin", return_value="ffmpeg-test") as ffmpeg,
                          patch.object(runner.subprocess, "run", side_effect=transcode) as process):
                        final = runner.finalize_mix(wav, {"singer": "歌手", "output_format": extension,
                                                        "artifact_retention": retention},
                                                    {"title": "歌名", "vocals": str(project)}, None)
                    self.assertEqual(final, job / f"final_mix.{extension}")
                    self.assertGreater(final.stat().st_size, 0)
                    self.assertEqual(wav.exists(), extension == "wav")
                    if extension == "wav":
                        ffmpeg.assert_not_called()
                        process.assert_not_called()
                    else:
                        ffmpeg.assert_called_once_with(None)
                        codec = process.call_args.args[0]
                        self.assertIn("flac" if extension == "flac" else "libmp3lame", codec)
                        self.assertEqual("320k" in codec, extension == "mp3")
                    manifest = json.loads((job / "manifest.json").read_text(encoding="utf-8"))
                    self.assertEqual(manifest["duration"], 2.0)
                    self.assertEqual(manifest["final_mix"], str(final))
                    self.assertEqual(manifest["output_format"], extension)
                    self.assertEqual(manifest["artifact_retention"], retention)
                    self.assertEqual((manifest["title"], manifest["singer"]), ("歌名", "歌手"))
                    self.assertLess(abs(time.time() - manifest["created_at"]), 5)
                    self.assertEqual(lyrics, sidecar_lyrics_path(final))
                    if retention == "final_only":
                        self.assertEqual({path.name for path in job.iterdir()}, {final.name, "manifest.json", lyrics.name})
                        self.assertEqual(plugin._manifest_vocal_path(str(job)), "")
                    else:
                        self.assertTrue(project.is_file() and shifted.is_file())
                        self.assertEqual(plugin._manifest_vocal_path(str(job)), str(project))

    def test_failed_or_empty_transcode_preserves_wav_and_project(self):
        wav = write_wav(self.root / "final_mix.wav")
        project = write_wav(self.root / "norm" / "vocal_norm.wav")

        def empty_output(command, **kwargs):
            Path(command[-1]).touch()
            return SimpleNamespace(returncode=0, stderr="")

        with (patch.object(runner, "ffmpeg_bin", return_value="ffmpeg-test"),
              patch.object(runner.subprocess, "run", side_effect=empty_output)):
            with self.assertRaisesRegex(RuntimeError, "转码失败"):
                runner.finalize_mix(wav, {"output_format": "flac"}, {"title": "Song"}, None)
        self.assertTrue(wav.is_file() and project.is_file())
        self.assertFalse(wav.with_suffix(".flac").exists())
        self.assertFalse((self.root / "manifest.json").exists())

    def test_real_flac_and_mp3_conversion_and_duration(self):
        try:
            executable = runner.ffmpeg_bin()
        except RuntimeError as exc:
            self.skipTest(str(exc))
        for extension in ("flac", "mp3"):
            with self.subTest(extension=extension):
                wav = write_wav(self.root / extension / "final_mix.wav")
                with patch.object(runner, "ffmpeg_bin", return_value=executable):
                    final = runner.finalize_mix(wav, {"output_format": extension}, {"title": "Song"}, None)
                self.assertAlmostEqual(audio_seconds(final), 2.0, delta=0.2)


class CacheManagerTests(TemporaryWorkspace):
    def setUp(self):
        super().setUp()
        self.work = self.root / "music_cover"
        self.cache = CoverCache(self.root / "cache.json")

    def song(self, name, extension="wav", *, created_at=123, project=True):
        job = self.work / name
        final = write_wav(job / f"final_mix.{extension}")
        manager.write_json(job / "manifest.json", {
            "title": f"Title {name}", "singer": "歌手", "conversion_engine": "svc",
            "created_at": created_at, "duration": 2, "final_mix": str(final),
        })
        sidecar_lyrics_path(final).write_text("{}", encoding="utf-8")
        if project:
            write_wav(job / "download" / "source.wav")
        return final

    def test_scan_and_hard_links(self):
        self.assertEqual(manager.scan_music_cache(self.work)["song_count"], 0)
        older = self.song("older")
        newer = self.song("newer", "flac", created_at=456)
        stem = self.work / "_stem_cache" / ("a" * 64) / "vocals.wav"
        stem.parent.mkdir(parents=True)
        source = older.parent / "download" / "source.wav"
        os.link(source, stem)
        scan = manager.scan_music_cache(self.work, [newer])
        self.assertEqual([song["id"] for song in scan["songs"]], ["newer", "older"])
        song = scan["songs"][0]
        self.assertEqual((song["title"], song["singer"], song["engine"]), ("Title newer", "歌手", "svc"))
        self.assertEqual((song["output_format"], song["duration"], song["created_at"]), ("flac", 2.0, 456))
        self.assertTrue(song["has_lyrics"] and song["has_project_files"] and song["is_active"])
        self.assertEqual(scan["stem_cache_count"], 1)
        logical = sum(path.stat().st_size for path in self.work.rglob("*") if path.is_file())
        self.assertEqual(scan["total_disk_bytes"], logical - source.stat().st_size)
        self.assertEqual(scan["stem_cache_bytes"], stem.stat().st_size)
        self.assertEqual(scan["project_total_bytes"], source.stat().st_size)
        self.assertEqual(scan["final_total_bytes"], older.stat().st_size + newer.stat().st_size)
        self.assertEqual(scan["songs_with_project_count"], 2)

    def test_prune_single_batch_all_and_active_protection(self):
        first = self.song("one", "mp3")
        second = self.song("two", "flac")
        active = self.song("playing")
        with self.assertRaises(ValueError):
            manager.prune_project_files(self.work, active.parent.name, active_dirs=[active])
        result = manager.prune_project_files(self.work, first.parent.name)
        self.assertGreater(result["freed_bytes"], 0)
        self.assertEqual({path.name for path in first.parent.iterdir()},
                         {first.name, "manifest.json", "final_mix.lyrics.json"})
        result = manager.prune_project_files(self.work, item_ids=[second.parent.name], active_dirs=[active.parent])
        self.assertGreater(result["freed_bytes"], 0)
        self.song("other")
        result = manager.prune_project_files(self.work, all=True, active_dirs=[active])
        self.assertEqual(result["protected_ids"], [active.parent.name])
        self.assertEqual(result["scan"]["songs_with_project_count"], 1)
        self.assertTrue((active.parent / "download").is_dir())

    def test_pruning_keeps_nested_lyrics_and_removes_empty_directories(self):
        final = self.song("full")
        lyrics = final.parent / "download" / "alternate.lyrics.json"
        lyrics.write_bytes(b"{}")
        (final.parent / "empty").mkdir()
        scan = manager.prune_project_files(self.work, "full")["scan"]
        self.assertTrue(lyrics.is_file())
        self.assertFalse((final.parent / "empty").exists())
        self.assertFalse((final.parent / "download" / "source.wav").exists())
        self.assertFalse(scan["songs"][0]["has_project_files"])

    def test_deleting_songs_updates_persisted_index_and_flat_sidecars(self):
        active = self.song("active")
        idle = self.song("idle", "flac")
        flat = write_wav(self.work / "legacy.mp3")
        sidecar = sidecar_lyrics_path(flat)
        sidecar.write_text("{}", encoding="utf-8")
        for name, path in [("active", active), ("idle", idle), ("legacy", flat)]:
            self.cache.store([name], "profile", str(path))
        other_process_cache = CoverCache(self.root / "cache.json")
        with self.assertRaises(ValueError):
            manager.delete_songs(self.work, ["idle", "active"], cover_cache=self.cache, active_dirs=[active])
        self.assertTrue(idle.exists())
        result = manager.delete_songs(self.work, ["idle", "legacy.mp3"], cover_cache=self.cache, active_dirs=[active])
        self.assertGreater(result["freed_bytes"], 0)
        self.assertEqual(result["scan"]["song_count"], 1)
        self.assertFalse(sidecar.exists())
        self.assertEqual(other_process_cache.stats()["entries"], 1)
        self.assertIsNone(other_process_cache.lookup(["idle", "legacy"], "profile"))
        self.assertEqual(other_process_cache.lookup(["active"], "profile")["output"], str(active))

    def test_rejects_traversal_and_reserved_names(self):
        good = self.song("歌 名")
        outside = write_wav(self.root / "outside.wav")
        for item_id in ("..", "../outside.wav", r"..\outside.wav", str(outside), "/tmp/file", "C:foo", "CON", "a.", "_STEM_CACHE"):
            with self.subTest(item_id=item_id), self.assertRaises(ValueError):
                manager.delete_songs(self.work, [item_id])
        self.assertTrue(outside.exists() and good.exists())
        with self.assertRaises(ValueError):
            manager.cached_final(self.work, str(self.work / ".." / outside.name))
        self.assertEqual(manager.cached_final(self.work, str(good)), good)

    def test_stem_clear_refuses_active_job_and_accounts_for_links(self):
        song = self.song("full")
        linked = song.parent / "download" / "source.wav"
        stem_dir = self.work / "_stem_cache" / ("a" * 64)
        stem_dir.mkdir(parents=True)
        os.link(linked, stem_dir / "vocals.wav")
        exclusive = stem_dir / "meta.json"
        exclusive.write_bytes(b"metadata")
        with self.assertRaises(ValueError):
            manager.clear_stem_cache(self.work, is_job_running=lambda: True)
        self.assertTrue(exclusive.exists())
        result = manager.clear_stem_cache(self.work, is_job_running=False)
        self.assertEqual(result["freed_bytes"], len(b"metadata"))
        self.assertEqual(result["scan"]["stem_cache_count"], 0)
        self.assertTrue(linked.exists())

    def test_localize_preserves_extensions_and_lyrics(self):
        with patch.object(plugin, "_work_dir", return_value=self.work):
            for extension in manager.OUTPUT_FORMATS:
                source = write_wav(self.root / extension / f"final_mix.{extension}")
                sidecar_lyrics_path(source).write_bytes(b"lyrics")
                target = Path(plugin._localize(str(source)))
                self.assertEqual(target.suffix, f".{extension}")
                self.assertEqual(sidecar_lyrics_path(target).read_bytes(), b"lyrics")
                self.assertFalse(plugin._is_shared_legacy_lyrics_path(sidecar_lyrics_path(target)))
                self.assertTrue(plugin._is_shared_legacy_lyrics_path(sidecar_lyrics_path(self.work / source.name)))


if __name__ == "__main__":
    unittest.main()

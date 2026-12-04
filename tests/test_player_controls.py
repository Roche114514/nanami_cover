from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from plugins.nanami_cover import cache_manager as manager, player, plugin
from plugins.nanami_cover.cover import SettingsStore
from plugins.nanami_cover.player import NullBackend, Player, PygameBackend, audio_seconds
from plugins.nanami_cover.queue import CoverQueue

from plugins.nanami_cover.tests.test_music_cache import TemporaryWorkspace, write_wav


class PlayerTests(TemporaryWorkspace):
    def setUp(self):
        super().setUp()
        self.audio = write_wav(self.root / "test.wav", seconds=10)
        self.now = 1000.0
        clock = patch.object(player.time, "time", side_effect=lambda: self.now)
        clock.start()
        self.addCleanup(clock.stop)

    def test_null_backend_and_player_seek_pause_and_tick(self):
        backend = NullBackend()
        notify, lyrics = Mock(), Mock()
        playback = Player(backend, on_change=notify, on_tick=lyrics)
        self.addCleanup(playback.close)
        playback._kick = Mock()
        self.assertEqual(audio_seconds(self.audio), 10)
        first = playback.enqueue(str(self.audio), "First")
        second = playback.enqueue(str(self.audio), "Second")
        playback._tick()
        self.assertEqual(playback.snapshot()["state"], "playing")
        self.now += 2
        self.assertTrue(playback.pause())
        self.now += 20
        self.assertEqual(playback.snapshot()["position"], 2)
        self.assertFalse(playback.seek(8, track_id=second.id))
        notify.reset_mock()
        lyrics.reset_mock()
        self.assertTrue(playback.seek(8, track_id=first.id))
        notify.assert_called_once()
        lyrics.assert_called_once_with("paused", first, 8.0)
        self.now += 20
        playback._tick()
        self.assertEqual(playback.snapshot()["position"], 8)
        self.assertEqual(playback.current_title(), "First")
        self.assertTrue(playback.toggle())
        self.now += 1
        self.assertEqual(playback.snapshot()["position"], 9)
        self.assertTrue(playback.seek(0.7))
        playback._tick()
        self.assertEqual(playback.snapshot()["position"], 0.7)
        self.assertEqual(playback.current_title(), "First")
        self.assertFalse(playback.seek(float("nan")))
        self.assertTrue(playback.toggle())
        self.assertTrue(playback.seek(100))
        playback._tick()
        self.assertEqual(playback.current_title(), "First")
        self.assertTrue(playback.resume())
        playback._tick()
        self.assertEqual(playback.current_title(), "Second")
        playback._tick()
        self.assertTrue(playback.skip())
        self.assertFalse(backend.is_busy())
        self.assertEqual(playback.pending(), 0)
        self.assertFalse(playback.skip())

    def test_pygame_8_channel_frames_seek_playing_and_paused(self):
        raw = bytes(range(256)) * 10  # 160 frames of 16 bytes each
        source = Mock()
        source.get_raw.return_value = raw
        source.get_length.return_value = 10.0
        first_slice, second_slice = Mock(), Mock()
        channel = Mock()
        mixer = SimpleNamespace(get_init=Mock(return_value=(44100, -16, 8)), get_num_channels=Mock(return_value=8),
                                set_num_channels=Mock(), Channel=Mock(return_value=channel),
                                Sound=Mock(side_effect=[source, first_slice, second_slice]))
        fake_pygame = SimpleNamespace(mixer=mixer, error=RuntimeError)
        with patch.dict(sys.modules, {"pygame": fake_pygame}):
            backend = PygameBackend(channel_index=31)
        mixer.Channel.assert_called_once_with(31)
        self.assertEqual(backend.load(str(self.audio)), 10)
        backend.play()
        self.assertTrue(backend.seek(2.37))
        offset = int(2.37 / 10 * 160) * 16
        mixer.Sound.assert_called_with(buffer=raw[offset:])
        channel.play.assert_called_with(first_slice)
        self.now += 0.5
        self.assertAlmostEqual(backend.position(), 2.87)
        backend.pause()
        channel.pause.assert_called_once()
        self.now += 100
        self.assertAlmostEqual(backend.position(), 2.87)
        channel.play.reset_mock()
        self.assertTrue(backend.seek(6.91))
        mixer.Sound.assert_called_with(buffer=raw[int(6.91 / 10 * 160) * 16:])
        self.assertEqual(backend.position(), 6.91)
        channel.play.assert_not_called()
        backend.set_volume(0.3)
        second_slice.set_volume.assert_called_with(0.3)
        backend.resume()
        channel.play.assert_called_once_with(second_slice)
        channel.unpause.assert_not_called()
        channel.get_busy.return_value = False
        self.assertTrue(backend.is_busy(), "Mixer startup grace after resumed seek")
        self.now += 0.3
        self.assertAlmostEqual(backend.position(), 7.21)
        self.assertTrue(backend.seek(100))
        self.assertEqual(backend.position(), 10.0)
        self.assertFalse(backend.is_busy())
        source.get_raw.assert_called_once()

    def test_decode_in_memory_when_pygame_rejects_compressed_file(self):
        class DecodeError(Exception):
            pass

        converted_sound = Mock()
        converted_sound.get_length.return_value = 10.0
        mixer = SimpleNamespace(get_init=Mock(return_value=(44100, -16, 8)), get_num_channels=Mock(return_value=32),
                                Channel=Mock(), Sound=Mock(side_effect=[DecodeError(), converted_sound]))
        with patch.dict(sys.modules, {"pygame": SimpleNamespace(mixer=mixer, error=DecodeError)}):
            backend = PygameBackend()
        file = self.audio.with_suffix(".flac")
        file.write_bytes(b"compressed")
        expected_wav = self.audio.read_bytes()
        with (patch.object(player, "_ffmpeg_executable", return_value="ffmpeg-test"),
              patch.object(player.subprocess, "run", return_value=SimpleNamespace(stdout=expected_wav)) as decode):
            self.assertEqual(backend.load(str(file)), 10)
        self.assertIn("pipe:1", decode.call_args.args[0])
        stream = mixer.Sound.call_args.kwargs["file"]
        self.assertIsInstance(stream, io.BytesIO)
        self.assertEqual(stream.getvalue(), expected_wav)

    def test_ffprobe_duration_for_compressed_audio(self):
        file = self.root / "test.mp3"
        file.write_bytes(b"compressed")
        with (patch.object(player.shutil, "which", return_value="ffprobe-test"),
              patch.object(player.subprocess, "run", return_value=SimpleNamespace(stdout="17.25\n")) as probe):
            self.assertEqual(audio_seconds(file), 17.25)
        self.assertIn("format=duration", probe.call_args.args[0])
        self.assertEqual(audio_seconds(self.root / "missing.wav"), 0)


class CrossProcessControlTests(TemporaryWorkspace):
    def setUp(self):
        super().setUp()
        self.work = self.root / "music_cover"
        self.state = self.root / "state"
        self.bridge, self.chat = plugin.NanamiCoverPlugin(), plugin.NanamiCoverPlugin()
        self.web_snapshot = self.root / "queue.json"
        self.playback_path = plugin._control_dir(self.state) / "playback.json"
        for instance in (self.bridge, self.chat):
            instance._state_root = self.state
            instance._store = SettingsStore(self.state / "settings.yaml")
            instance._queue = CoverQueue(snapshot_path=self.web_snapshot, playback_path=self.playback_path)
        self.chat._ticker_started = True
        self.assertTrue(self.chat._acquire_consumer_lock())
        self.addCleanup(self.chat._release_consumer_lock)
        self.chat._player = Player(NullBackend(), on_change=self.chat._write_snapshot_safe)
        self.chat._player._kick = Mock()
        self.chat._lyrics = Mock()
        self.chat._lyrics.current_text.return_value = ""
        self.addCleanup(self.chat._player.close)
        setup = patch.object(plugin, "_work_dir", return_value=self.work)
        setup.start()
        self.addCleanup(setup.stop)
        self.audio = write_wav(self.work / "a" / "final_mix.wav", seconds=10)
        self.other = write_wav(self.work / "b" / "final_mix.wav", seconds=10)

    def command_paths(self):
        return plugin._command_paths(self.state)

    def current(self):
        return manager.read_json(self.web_snapshot)["playback"]["current"]

    def test_bridge_commands_and_immediate_snapshots(self):
        self.assertEqual(self.bridge._play_cached_cover({"item_id": "a", "mode": "now"})["kind"], "success")
        self.assertEqual(self.bridge._play_cached_cover({"item_id": "b", "mode": "enqueue"})["kind"], "success")
        paths = self.command_paths()
        self.assertEqual(len(paths), 2)
        self.assertEqual([manager.read_json(path)["mode"] for path in paths], ["now", "enqueue"])
        self.assertFalse(list(plugin._control_dir(self.state).glob("*.tmp")))
        self.chat._consume_playback_commands()
        self.chat._player._tick()
        self.assertEqual(self.current()["path"], str(self.audio))
        self.assertEqual(self.current()["state"], "playing")
        self.assertEqual([one["path"] for one in manager.read_json(self.web_snapshot)["playback"]["waiting"]], [str(self.other)])
        self.assertEqual(self.command_paths(), [])

        self.bridge._toggle_pause_cover()
        self.bridge._seek_cover({"position": 4.5, "track_id": self.current()["id"]})
        self.assertEqual([manager.read_json(path)["action"] for path in self.command_paths()], ["toggle_pause", "seek"])
        self.chat._consume_playback_commands()
        self.chat._player._tick()
        self.assertEqual((self.current()["state"], self.current()["position"]), ("paused", 4.5))
        self.chat._toggle_pause_cover()
        self.assertEqual(self.current()["state"], "playing")
        self.assertEqual(self.command_paths(), [])
        self.bridge._skip_cover()
        self.assertEqual(manager.read_json(self.command_paths()[0])["action"], "skip")
        self.chat._consume_playback_commands()
        self.chat._player._tick()
        self.assertEqual(self.current()["path"], str(self.other))

        marker = plugin._control_dir(self.state) / plugin.SKIP_REQUEST
        marker.write_text("legacy", encoding="utf-8")
        self.chat._consume_playback_commands()
        self.assertFalse(marker.exists())
        self.assertIsNone(self.current())

    def test_pending_playback_and_running_job_protect_cache(self):
        self.bridge._play_cached_cover({"item_id": "a", "mode": "now"})
        self.assertEqual(self.bridge._delete_cached_song({"item_id": "a"})["kind"], "error")
        self.chat._consume_playback_commands()
        self.chat._player._tick()
        self.assertEqual(self.bridge._delete_cached_song({"item_id": "a"})["kind"], "error")

        marker = self.chat._job_marker("testing")
        with manager.file_lock(marker.with_suffix(".lock")):
            manager.write_json(marker, {"job_dir": str(self.other.parent)})
            scan = self.bridge._list_music_cache()
            self.assertTrue(scan["is_job_running"])
            self.assertTrue(all(song["is_active"] for song in scan["scan"]["songs"]))
            self.assertEqual(self.bridge._delete_cached_song({"item_id": "b"})["kind"], "error")
            self.assertEqual(self.bridge._clear_stem_cache()["kind"], "error")
        self.assertFalse(self.bridge._list_music_cache()["is_job_running"])
        self.assertEqual(self.bridge._delete_cached_song({"item_id": "b"})["kind"], "success")

    def test_invalid_commands_are_rejected_without_blocking_the_queue(self):
        self.assertEqual(self.bridge._seek_cover({"position": "inf"})["kind"], "error")
        self.assertEqual(self.bridge._play_cached_cover({"item_id": "../escape", "mode": "now"})["kind"], "error")
        outside = write_wav(self.root / "outside.wav")
        self.assertTrue(plugin._request_playback(self.state, {"action": "play_file", "path": str(outside), "mode": "now"}))
        self.bridge._play_cached_cover({"item_id": "a", "mode": "now"})
        self.chat._consume_playback_commands()
        self.chat._player._tick()
        self.assertEqual(self.current()["path"], str(self.audio))
        self.assertEqual(self.command_paths(), [])

    def test_playback_updates_keep_the_synthesis_snapshot(self):
        self.web_snapshot.write_text(json.dumps({"running": {"id": "bridge-job"}, "queued": []}), encoding="utf-8")
        self.chat._play_cached_cover({"item_id": "a", "mode": "now"})
        self.chat._player._tick()
        snapshot = manager.read_json(self.web_snapshot)
        self.assertEqual(snapshot["running"]["id"], "bridge-job")
        self.assertEqual(snapshot["playback"]["current"]["path"], str(self.audio))

    def test_separate_process_can_publish_playback_commands(self):
        command = {"action": "play_file", "mode": "now", "path": str(self.audio),
                   "title": "Subprocess cover", "singer": "Singer", "lyrics_path": ""}
        subprocess.run([
            sys.executable, "-B", "-c",
            "import json, sys; from pathlib import Path; from plugins.nanami_cover.plugin import _request_playback; "
            "assert _request_playback(Path(sys.argv[1]), json.loads(sys.argv[2]))",
            str(self.state), json.dumps(command),
        ], check=True, capture_output=True, timeout=15)
        self.chat._consume_playback_commands()
        self.chat._player._tick()
        self.assertEqual((self.current()["title"], self.current()["singer"]), ("Subprocess cover", "Singer"))
        self.assertEqual(self.command_paths(), [])

    def test_list_music_cache_with_real_cover_runner(self):
        from plugins.nanami_cover.cover import CoverRunner, CoverSettings

        runner = CoverRunner(lambda: CoverSettings())
        self.bridge._runner = runner
        res_idle = self.bridge._list_music_cache()
        self.assertIn("scan", res_idle)
        self.assertFalse(res_idle["is_job_running"])
        runner._busy = True
        res_busy = self.bridge._list_music_cache()
        self.assertIn("scan", res_busy)
        self.assertTrue(res_busy["is_job_running"])

    def test_local_playback_works_without_chat_init(self):
        from plugins.nanami_cover.cover import CoverJob

        local_state = self.root / "local_state"
        local_snapshot = self.root / "local_queue.json"
        local_playback = plugin._control_dir(local_state) / "playback.json"
        local = plugin.NanamiCoverPlugin()
        local._state_root = local_state
        local._store = SettingsStore(local_state / "settings.yaml")
        local._queue = CoverQueue(snapshot_path=local_snapshot, playback_path=local_playback)
        local._lyrics = Mock()
        local._lyrics.current_text.return_value = ""
        def cleanup_local():
            import time

            local.shutdown()
            time.sleep(0.25)

        self.addCleanup(cleanup_local)

        created_players = []

        def fake_shared_player(on_change, *, on_tick=None):
            player = Player(NullBackend(), on_change=on_change, on_tick=on_tick)
            created_players.append(player)
            return player

        with patch.object(plugin, "_shared_player", side_effect=fake_shared_player), \
             patch.object(plugin, "_emit"):
            local._deliver(CoverJob(query="a", source="local", pick_index=0,
                                    final=str(self.audio), job_dir=str(self.audio.parent),
                                    singer="Nanami", title_hint="Song A"))
            self.assertTrue(local._ticker_started)
            self.assertEqual(plugin._command_paths(local_state), [])
            local._player._tick()
            snap = manager.read_json(local_snapshot)["playback"]["current"]
            self.assertEqual(snap["path"], str(self.audio))
            self.assertEqual(snap["state"], "playing")

            self.assertEqual(local._play_cached_cover({"item_id": "b", "mode": "now"})["kind"], "success")
            local._player._tick()
            snap = manager.read_json(local_snapshot)["playback"]["current"]
            self.assertEqual(snap["path"], str(self.other))
            self.assertEqual(local._toggle_pause_cover()["kind"], "success")
            self.assertEqual(local._seek_cover({"position": 3.0, "track_id": snap["id"]})["kind"], "success")
            local._player._tick()
            snap = manager.read_json(local_snapshot)["playback"]["current"]
            self.assertEqual((snap["state"], snap["position"]), ("paused", 3.0))
            self.assertEqual(local._skip_cover()["kind"], "success")
            self.assertIsNone(manager.read_json(local_snapshot)["playback"]["current"])
            self.assertEqual(plugin._command_paths(local_state), [])

        for p in created_players:
            p.close()

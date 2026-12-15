from unittest.mock import Mock, patch

from plugins.nanami_cover import client, get_client, plugin
from plugins.nanami_cover.cover import CoverJob, CoverSettings
from plugins.nanami_cover.queue import CoverQueue
from plugins.nanami_cover.tests.test_music_cache import TemporaryWorkspace, write_wav


class ClientTests(TemporaryWorkspace):
    def setUp(self):
        super().setUp()
        self.host = plugin.NanamiCoverPlugin()
        self.host._state_root = self.root / "state"
        self.host._store = Mock()
        self.host._store.get.return_value = CoverSettings(skip_rvc=True, cache=True)
        self.host._queue = CoverQueue()
        self.host._queue._ensure_worker = Mock()
        self.host._runner = Mock(busy=False)
        self.host._cache = Mock()
        self.host._cache.lookup.return_value = None
        self.host._deliver = Mock()
        self.host._runtime_character_records = Mock(return_value=[])
        self.audio = write_wav(self.root / "music" / "song" / "final_mix.wav")
        for context in (patch.object(client, "_active", self.host),
                        patch.object(plugin, "_work_dir", return_value=self.root / "music")):
            context.start()
            self.addCleanup(context.stop)
        self.api = get_client()

    def test_submit_and_read(self):
        def run(title, **kwargs):
            kwargs["on_done"](CoverJob(title, "bilibili", 0, final=str(self.audio)))
            return True, ""

        self.host._runner.start.side_effect = run
        key = self.api.submit_cover("song", "Alice")
        with self.assertRaises(RuntimeError):
            self.api.get_result(key)
        self.host._queue._loop()
        self.assertEqual(self.host._runner.start.call_args.kwargs["settings_snapshot"].character_name, "Alice")
        self.assertEqual(self.api.get_status(key)["state"], "done")
        self.assertFalse(self.api.cancel_cover(key))
        self.assertEqual(self.api.get_result(key), ("wav", self.audio.read_bytes()))
        song, = self.api.list_covers()
        self.assertEqual(set(song), {"id", "title", "singer"})
        self.assertEqual(self.api.get_result(song["id"]), self.api.get_result(key))
        self.host._deliver.assert_not_called()

    def test_cache_delivery_opt_in_and_original_default(self):
        self.host._cache.lookup.return_value = {"output": str(self.audio)}
        key = self.api.submit_cover("song")
        self.assertEqual(self.api.get_status(key)["progress"], 1.0)
        self.host._deliver.assert_not_called()
        self.api.submit_cover("song", deliver=True)
        self.host._submit("song", "bilibili")
        self.assertEqual(self.host._deliver.call_count, 2)
        self.host._runner.start.assert_not_called()

    def test_failure_and_cancel(self):
        key = self.api.submit_cover("song")
        with self.assertRaises(KeyError):
            get_client().cancel_cover(key)
        self.assertTrue(self.api.cancel_cover(key))
        self.assertEqual(self.api.get_status(key)["state"], "cancelled")

        def fail(title, **kwargs):
            kwargs["on_done"](CoverJob(title, "bilibili", 0, error="failed"))
            return True, ""

        self.host._runner.start.side_effect = fail
        other = self.api.submit_cover("other")
        self.host._queue._loop()
        self.assertEqual(self.api.get_status(other)["state"], "failed")
        self.host._deliver.assert_not_called()

    def test_invalid_input_and_stale_client(self):
        with self.assertRaises(ValueError):
            self.api.submit_cover("song", source="local")
        with self.assertRaises(ValueError):
            self.api.submit_cover("../song")
        with self.assertRaises(KeyError):
            self.api.get_result("cache:../song")
        self.host._cache.lookup.return_value = {"output": str(write_wav(self.root / "other.wav"))}
        with self.assertRaises(ValueError):
            self.api.get_result(self.api.submit_cover("song"))
        with patch.object(client, "_active", None), self.assertRaises(RuntimeError):
            self.api.list_covers()

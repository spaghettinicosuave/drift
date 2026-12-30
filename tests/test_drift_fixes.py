import argparse
import os
import sys
import tempfile
import threading
import unittest
import wave
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from drift import Engine, write_wav
from drift.__main__ import positive_float, positive_int, variant_arg
from drift.output import PygamePlayer
from drift.server import AudioServer


class DriftFixTests(unittest.TestCase):
    def test_demo_and_sfx_lab_load_font_survives_sysfont_typeerror(self):
        try:
            import pygame
        except ImportError:
            self.skipTest("pygame not installed")
        import demo
        import sfx_lab

        pygame.font.init()
        try:
            with patch.object(pygame.font, "SysFont", side_effect=TypeError("bad registry int")):
                f1 = demo._load_font(16)
                f2 = demo._load_font(28, bold=True)
                f3 = sfx_lab._load_font(15)
                self.assertIsInstance(f1, pygame.font.Font)
                self.assertIsInstance(f2, pygame.font.Font)
                self.assertIsInstance(f3, pygame.font.Font)
        finally:
            pygame.font.quit()

    def test_pygame_player_feed_exits_cleanly_when_stopped_before_first_chunk(self):
        player = PygamePlayer.__new__(PygamePlayer)
        player._stop = threading.Event()
        player._stop.set()
        player._ready = []
        player._cv = threading.Condition()
        player.underruns = 0
        player.channel = MagicMock()

        # Previously crashed with TypeError: ch.play(None)
        player._feed()
        player.channel.play.assert_not_called()

    def test_cli_validators_reject_malformed_inputs(self):
        self.assertEqual(variant_arg("drums=808"), ("drums", "808"))
        for bad in ("drums", "=808", "drums="):
            with self.assertRaises(argparse.ArgumentTypeError):
                variant_arg(bad)

        self.assertEqual(positive_float("1.5"), 1.5)
        for bad in ("0", "-2", "abc"):
            with self.assertRaises(argparse.ArgumentTypeError):
                positive_float(bad)

        self.assertEqual(positive_int("44100"), 44100)
        for bad in ("0", "-10", "xyz"):
            with self.assertRaises(argparse.ArgumentTypeError):
                positive_int(bad)

    def test_write_wav_rejects_non_positive_seconds_and_writes_valid_wav(self):
        eng = Engine("meadow", sr=22050, seed=42)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "clip.wav"
            with self.assertRaises(ValueError):
                write_wav(eng, str(out), 0)
            write_wav(eng, str(out), 0.25)
            with wave.open(str(out), "rb") as w:
                self.assertEqual(w.getnchannels(), 2)
                self.assertEqual(w.getframerate(), 22050)
                self.assertEqual(w.getnframes(), int(0.25 * 22050))

    def test_audio_server_stats_works_cross_platform(self):
        try:
            import pygame  # noqa: F401
        except ImportError:
            self.skipTest("pygame not installed")

        with tempfile.TemporaryDirectory() as tmp:
            disk_file = Path(tmp) / "out.raw"
            prev = os.environ.get("DRIFT_DISKAUDIOFILE")
            os.environ["DRIFT_DISKAUDIOFILE"] = str(disk_file)
            server = None
            try:
                server = AudioServer("meadow", seed=42, sr=22050, python=sys.executable)
                st = server.stats(timeout=5.0)
                self.assertIsInstance(st, dict)
                self.assertIn("underruns", st)
                self.assertIn("state", st)
            finally:
                if server is not None:
                    server.stop()
                if prev is None:
                    os.environ.pop("DRIFT_DISKAUDIOFILE", None)
                else:
                    os.environ["DRIFT_DISKAUDIOFILE"] = prev


if __name__ == "__main__":
    unittest.main()

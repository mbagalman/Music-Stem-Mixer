import copy
import math
import os
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

import numpy as np

import stem_mixer_oop as mixer

try:
    import soundfile as sf

    HAVE_SOUNDFILE_FOR_TESTS = True
except Exception:
    sf = None
    HAVE_SOUNDFILE_FOR_TESTS = False


def base_config():
    return {
        "sample_rate": 48000,
        "stem_detection": {
            "vocals": ["vox", "vocal"],
            "drums": ["drum"],
            "bass": ["bass"],
        },
        "alignment": {"enabled": False, "threshold_dbfs": -45.0, "min_offset_ms": 25.0},
        "chains": {
            "default": {
                "hpf_hz": 50.0,
                "stereo_width": 1.0,
                "compressor": {
                    "threshold_db": -20.0,
                    "ratio": 2.0,
                    "attack_ms": 15.0,
                    "release_ms": 120.0,
                },
                "eq_peaks": [],
                "parallel_comp_blend": 0.0,
            },
            "vocals": {
                "hpf_hz": 80.0,
                "stereo_width": 1.0,
                "deesser": {
                    "mode": "builtin",
                    "amount": 0.8,
                    "frequency_hz": 6000.0,
                    "ratio": 4.0,
                },
                "compressor": {
                    "threshold_db": -18.0,
                    "ratio": 2.5,
                    "attack_ms": 10.0,
                    "release_ms": 80.0,
                },
                "eq_peaks": [],
                "parallel_comp_blend": 0.0,
            },
        },
        "buses": {
            "default": {
                "target_rms_dbfs": -20.0,
                "gain_db": 0.0,
                "pan": 0.0,
                "stereo_width": 1.0,
            },
            "vocals": {
                "target_rms_dbfs": -18.0,
                "gain_db": 0.0,
                "pan": 0.0,
                "stereo_width": 1.0,
            },
        },
        "sidechain": {"enabled": False},
        "master": {
            "hpf_hz": 30.0,
            "compressor": {
                "threshold_db": -14.0,
                "ratio": 1.4,
                "attack_ms": 15.0,
                "release_ms": 150.0,
            },
            "limiter": {"ceiling_dbfs": -1.0, "release_ms": 100.0},
            "target_lufs": -14.0,
            "reference_match": {
                "tonal_balance_mode": "off",
                "amount": 0.0,
                "max_tilt_db_per_octave": 3.0,
            },
            "multiband": {"enabled": False},
        },
    }


class FakeStem:
    def __init__(self, role, audio):
        self.role = role
        self.audio = audio
        self.path = Path(f"{role}.wav")
        self.input_stats = {
            "input_rms_dbfs": mixer.calc_rms_dbfs(audio),
            "input_peak_dbfs": mixer.calc_peak_dbfs(audio),
            "leading_silence_ms": 0.0,
            "silent": False,
        }
        self.stats = {}
        self.diagnostics = []


class StemMixerTests(unittest.TestCase):
    def test_normalize_config_migrates_deprecated_fields(self):
        cfg = base_config()
        cfg["chains"]["vocals"]["target_rms_dbfs"] = -19.0
        cfg["chains"]["vocals"]["external_deesser_vst3"] = "plugin.vst3"
        del cfg["buses"]["vocals"]["target_rms_dbfs"]
        cfg["master"]["limiter_ceil_dbfs"] = -1.5

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            normalized = mixer.normalize_config(copy.deepcopy(cfg))

        self.assertEqual(normalized["buses"]["vocals"]["target_rms_dbfs"], -19.0)
        self.assertEqual(normalized["chains"]["vocals"]["deesser"]["mode"], "external")
        self.assertEqual(
            normalized["chains"]["vocals"]["deesser"]["external_deesser_vst3"],
            "plugin.vst3",
        )
        self.assertEqual(normalized["master"]["limiter"]["ceiling_dbfs"], -1.5)
        self.assertGreaterEqual(len(caught), 3)

    def test_validate_config_rejects_invalid_multiband(self):
        cfg = base_config()
        cfg["master"]["multiband"] = {
            "enabled": True,
            "bands": [],
            "ratios": [1.5],
            "threshold_db": -20.0,
            "attack_ms": 10.0,
            "release_ms": 120.0,
        }
        with self.assertRaises(ValueError):
            mixer.validate_config(cfg)

    def test_peak_limiter_enforces_ceiling(self):
        y = np.vstack(
            [
                np.array([0.0, 2.0, -2.0, 0.5], dtype=np.float32),
                np.array([0.0, -1.5, 1.5, -0.25], dtype=np.float32),
            ]
        )
        limited = mixer.apply_peak_limiter(y, 48000, -1.0, 100.0)
        self.assertLessEqual(np.max(np.abs(limited)), mixer.db_to_amp(-1.0) + 1e-5)

    def test_validate_config_rejects_invalid_eq_peaks(self):
        cfg = base_config()
        cfg["chains"]["default"]["eq_peaks"] = [
            {"freq": -100.0, "gain_db": 2.0, "q": 1.0}
        ]
        with self.assertRaises(ValueError):
            mixer.validate_config(cfg)
        cfg["chains"]["default"]["eq_peaks"] = [
            {"freq": 100.0, "gain_db": 2.0, "q": -1.0}
        ]
        with self.assertRaises(ValueError):
            mixer.validate_config(cfg)
        cfg["chains"]["default"]["eq_peaks"] = [{"gain_db": 2.0, "q": 1.0}]
        with self.assertRaises(ValueError):
            mixer.validate_config(cfg)

    def test_sidechain_updates_bus_stats(self):
        cfg = base_config()
        cfg["sidechain"] = {
            "enabled": True,
            "trigger": "drums",
            "targets": ["bass"],
            "amount": 1.0,
            "attack_ms": 1.0,
            "release_ms": 10.0,
            "mode": "broadband",
        }

        t = np.arange(48000) / 48000
        drum_audio = np.vstack(
            [np.ones_like(t, dtype=np.float32), np.ones_like(t, dtype=np.float32)]
        )
        bass_audio = np.vstack(
            [np.ones_like(t, dtype=np.float32), np.ones_like(t, dtype=np.float32)]
        )

        instance = mixer.Mixer(
            files=[], cfg=cfg, sr_cli=48000, chunk_samples=4096, reference=None
        )

        drum_bus = mixer.Bus("drums", [FakeStem("drums", drum_audio)], {}, 48000)
        drum_bus.audio = drum_audio
        drum_bus.stats["post_rms_dbfs"] = mixer.calc_rms_dbfs(drum_audio)

        bass_bus = mixer.Bus("bass", [FakeStem("bass", bass_audio)], {}, 48000)
        bass_bus.audio = bass_audio
        bass_bus.stats["post_rms_dbfs"] = mixer.calc_rms_dbfs(bass_audio)

        instance.buses = {"drums": drum_bus, "bass": bass_bus}
        pre_duck_rms = bass_bus.stats["post_rms_dbfs"]

        instance.apply_sidechain()

        post_duck_rms = bass_bus.stats["post_rms_dbfs"]
        self.assertLess(post_duck_rms, pre_duck_rms)

    def test_envelope_follower_empty_array(self):
        empty = np.array([], dtype=np.float32)
        out = mixer.envelope_follower(empty, 48000, 1.0, 10.0)
        self.assertEqual(out.size, 0)

    def test_loudness_normalization_silent_mix(self):
        cfg = base_config()
        instance = mixer.Mixer(
            files=[],
            cfg=cfg,
            sr_cli=48000,
            chunk_samples=4096,
            reference=None,
        )
        instance.mix = np.zeros((2, 48000), dtype=np.float32)
        instance._apply_loudness_and_reference()
        self.assertFalse(np.isnan(instance.mix).any())
        self.assertTrue(
            any("Mix is silent" in diag for diag in instance.report["diagnostics"])
        )

    def test_parse_args_invalid_chunk_samples(self):
        import sys

        with mock.patch.object(
            sys,
            "argv",
            [
                "stem_mixer_oop.py",
                "--in",
                "foo",
                "--config",
                "bar",
                "--chunk_samples",
                "0",
            ],
        ):
            with self.assertRaises(SystemExit):
                mixer.parse_args()

    def test_builtin_deesser_reduces_high_band_energy(self):
        sr = 48000
        t = np.arange(sr // 4) / sr
        low = 0.2 * np.sin(2 * math.pi * 220 * t)
        high = 0.9 * np.sin(2 * math.pi * 8000 * t)
        signal = np.vstack([low + high, low + high]).astype(np.float32)
        cfg = {
            "mode": "builtin",
            "frequency_hz": 5000.0,
            "threshold_db": -30.0,
            "ratio": 6.0,
            "amount": 1.0,
            "attack_ms": 1.0,
            "release_ms": 80.0,
        }
        before_high = mixer.split_low_high(signal, 5000.0, sr)[1]
        after = mixer.apply_builtin_deesser(signal, sr, cfg)
        after_high = mixer.split_low_high(after, 5000.0, sr)[1]
        self.assertLess(np.max(np.abs(after_high)), np.max(np.abs(before_high)))

    def test_bus_normalization_is_role_level(self):
        tone = np.sin(2 * math.pi * 440 * (np.arange(4800) / 48000.0)).astype(
            np.float32
        )
        audio = np.vstack([tone, tone])
        cfg = {
            "target_rms_dbfs": -20.0,
            "gain_db": 0.0,
            "pan": 0.0,
            "stereo_width": 1.0,
        }
        one = mixer.Bus("guitar", [FakeStem("guitar", audio)], cfg, 48000)
        two = mixer.Bus(
            "guitar", [FakeStem("guitar", audio), FakeStem("guitar", audio)], cfg, 48000
        )
        one.process()
        two.process()
        self.assertAlmostEqual(
            one.stats["post_rms_dbfs"], two.stats["post_rms_dbfs"], places=2
        )

    def test_integration_smoke_with_synthetic_audio(self):
        cfg = base_config()
        cfg["sidechain"] = {
            "enabled": True,
            "trigger": "drums",
            "targets": ["bass"],
            "amount": 0.2,
            "attack_ms": 5.0,
            "release_ms": 80.0,
            "mode": "low_band",
            "low_band_hz": 150.0,
        }
        cfg["buses"]["bass"] = {
            "target_rms_dbfs": -19.0,
            "gain_db": 0.0,
            "pan": 0.0,
            "stereo_width": 1.0,
            "mono_below_hz": 150.0,
        }

        # 1 s of audio — long enough to exceed pyloudnorm's 400 ms block size when installed.
        sr = 48000
        t = np.arange(sr) / sr
        library = {
            "song_vocal.wav": np.vstack(
                [
                    0.2 * np.sin(2 * math.pi * 440 * t),
                    0.2 * np.sin(2 * math.pi * 440 * t),
                ]
            ).astype(np.float32),
            "song_drum.wav": np.vstack(
                [0.4 * np.sin(2 * math.pi * 60 * t), 0.4 * np.sin(2 * math.pi * 60 * t)]
            ).astype(np.float32),
            "song_bass.wav": np.vstack(
                [
                    0.35 * np.sin(2 * math.pi * 80 * t),
                    0.35 * np.sin(2 * math.pi * 80 * t),
                ]
            ).astype(np.float32),
        }

        def fake_read(path, target_sr):
            return library[Path(path).name], target_sr

        with mock.patch.object(
            mixer, "read_audio_file", side_effect=fake_read
        ), mock.patch.object(
            mixer, "run_board", side_effect=lambda audio, board, sr, chunk: audio
        ), mock.patch.object(
            mixer, "Compressor", side_effect=lambda **kwargs: object()
        ), mock.patch.object(
            mixer, "HighpassFilter", side_effect=lambda *args, **kwargs: object()
        ), mock.patch.object(
            mixer, "HighShelfFilter", side_effect=lambda *args, **kwargs: object()
        ), mock.patch.object(
            mixer, "PeakFilter", side_effect=lambda *args, **kwargs: object()
        ):
            instance = mixer.Mixer(
                files=[
                    Path("song_vocal.wav"),
                    Path("song_drum.wav"),
                    Path("song_bass.wav"),
                ],
                cfg=cfg,
                sr_cli=None,
                chunk_samples=4096,
                reference=None,
            )
            instance.process_stems()
            instance.build_buses()
            instance.apply_sidechain()
            instance.render_mix()
            instance.master_chain()

        self.assertIsNotNone(instance.mix)
        self.assertIn("master_limiter", instance.report)
        self.assertIn("vocals", instance.buses)
        self.assertLessEqual(np.max(np.abs(instance.mix)), mixer.db_to_amp(-1.0) + 1e-4)


@unittest.skipUnless(HAVE_SOUNDFILE_FOR_TESTS, "soundfile not installed")
class AudioLoadTests(unittest.TestCase):
    """Real on-disk WAV round-trip — no mocks of soundfile or stereoify."""

    def setUp(self):
        self.sr = 48000
        self.t = np.arange(self.sr // 4) / self.sr
        self.tone = np.sin(2 * math.pi * 440 * self.t).astype(np.float32)

    def _write(self, path: Path, data: np.ndarray) -> None:
        # soundfile expects (frames,) for mono and (frames, channels) for multi.
        sf.write(str(path), data, self.sr, subtype="FLOAT")

    def test_read_audio_file_loads_mono_as_stereo(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mono.wav"
            self._write(path, self.tone)
            audio, sr = mixer.read_audio_file(path, self.sr)
        self.assertEqual(sr, self.sr)
        self.assertEqual(audio.shape, (2, self.tone.shape[0]))
        np.testing.assert_allclose(audio[0], audio[1], atol=1e-6)
        np.testing.assert_allclose(audio[0], self.tone, atol=1e-5)

    def test_read_audio_file_preserves_stereo(self):
        stereo = np.vstack([self.tone, -self.tone]).T  # (frames, 2)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "stereo.wav"
            self._write(path, stereo)
            audio, sr = mixer.read_audio_file(path, self.sr)
        self.assertEqual(sr, self.sr)
        self.assertEqual(audio.shape, (2, self.tone.shape[0]))
        np.testing.assert_allclose(audio[0], self.tone, atol=1e-5)
        np.testing.assert_allclose(audio[1], -self.tone, atol=1e-5)

    def test_stereoify_handles_one_by_n(self):
        # The exact shape produced by soundfile.read(always_2d=True) on mono, then .T.
        one_by_n = self.tone.reshape(1, -1)
        out = mixer.stereoify(one_by_n)
        self.assertEqual(out.shape, (2, self.tone.shape[0]))
        np.testing.assert_array_equal(out[0], out[1])

    def test_stereoify_handles_n_by_one(self):
        n_by_one = self.tone.reshape(-1, 1)
        out = mixer.stereoify(n_by_one)
        self.assertEqual(out.shape, (2, self.tone.shape[0]))
        np.testing.assert_array_equal(out[0], out[1])


@unittest.skipUnless(HAVE_SOUNDFILE_FOR_TESTS, "soundfile not installed")
class DeesserRoleTests(unittest.TestCase):
    """De-essing is driven by chain config, not by hard-coded role names."""

    def test_non_vocal_role_can_be_de_essed(self):
        cfg = base_config()
        cfg["stem_detection"]["harmony"] = ["harmony"]
        cfg["chains"]["harmony"] = {
            "hpf_hz": 80.0,
            "stereo_width": 1.0,
            "deesser": {
                "mode": "builtin",
                "frequency_hz": 6200.0,
                "threshold_db": -28.0,
                "ratio": 4.0,
                "amount": 0.5,
                "attack_ms": 2.0,
                "release_ms": 90.0,
            },
            "compressor": {
                "threshold_db": -18.0,
                "ratio": 2.0,
                "attack_ms": 10.0,
                "release_ms": 80.0,
            },
            "eq_peaks": [],
            "parallel_comp_blend": 0.0,
        }

        sr = cfg["sample_rate"]
        tone = (0.3 * np.sin(2 * math.pi * 440 * np.arange(sr) / sr)).astype(np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "song_harmony.wav"
            sf.write(str(path), tone, sr, subtype="FLOAT")
            stem = mixer.Stem(path, sr, cfg)
            stem.process(chunk_samples=4096)

        self.assertEqual(stem.role, "harmony")
        self.assertEqual(stem.stats["deesser_mode"], "builtin")

    def test_external_deesser_without_path_falls_back_to_builtin(self):
        cfg = base_config()
        cfg["chains"]["vocals"]["deesser"] = {
            "mode": "external",
            # Notably: no external_deesser_vst3 key.
            "frequency_hz": 6000.0,
            "ratio": 4.0,
            "amount": 0.5,
        }
        sr = cfg["sample_rate"]
        tone = (0.3 * np.sin(2 * math.pi * 440 * np.arange(sr) / sr)).astype(np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "song_vocal.wav"
            sf.write(str(path), tone, sr, subtype="FLOAT")
            stem = mixer.Stem(path, sr, cfg)
            mode, plugin, plug_path = stem._resolve_deesser()

        self.assertEqual(stem.role, "vocals")
        self.assertEqual(mode, "builtin")
        self.assertIsNone(plugin)
        self.assertIsNone(plug_path)
        self.assertTrue(
            any(
                "no external_deesser_vst3 path configured" in d
                for d in stem.diagnostics
            ),
            f"expected 'no path configured' diagnostic, got: {stem.diagnostics}",
        )

    def test_role_with_no_deesser_config_stays_off(self):
        cfg = base_config()
        sr = cfg["sample_rate"]
        tone = (0.3 * np.sin(2 * math.pi * 60 * np.arange(sr) / sr)).astype(np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "song_drum.wav"
            sf.write(str(path), tone, sr, subtype="FLOAT")
            stem = mixer.Stem(path, sr, cfg)
            stem.process(chunk_samples=4096)

        self.assertEqual(stem.role, "drums")
        self.assertEqual(stem.stats["deesser_mode"], "off")


@unittest.skipUnless(HAVE_SOUNDFILE_FOR_TESTS, "soundfile not installed")
class FullPipelineIntegrationTests(unittest.TestCase):
    """End-to-end: real on-disk WAVs, real pedalboard, real limiter — no mocks.

    Complements the fast mocked smoke test (test_integration_smoke_with_synthetic_audio).
    Specifically guards against bugs that only surface when the real DSP path runs,
    e.g. the P0-1 mono-load crash that the mocked test could not catch.
    """

    def test_full_render_from_disk(self):
        sr = 48000
        t = np.arange(sr) / sr  # 1 s — over pyloudnorm's 400 ms block size

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            stems_dir = tmp_path / "stems"
            stems_dir.mkdir()

            # Mono vocal — exercises stereoify's (1, N) branch (the P0-1 path).
            vocal = (0.3 * np.sin(2 * math.pi * 440 * t)).astype(np.float32)
            sf.write(str(stems_dir / "song_vocal.wav"), vocal, sr, subtype="FLOAT")

            # Stereo drum (slightly decorrelated channels).
            drum_l = (0.4 * np.sin(2 * math.pi * 60 * t)).astype(np.float32)
            drum_r = (0.4 * np.sin(2 * math.pi * 60 * t + 0.1)).astype(np.float32)
            sf.write(
                str(stems_dir / "song_drum.wav"),
                np.vstack([drum_l, drum_r]).T,
                sr,
                subtype="FLOAT",
            )

            # Stereo bass.
            bass_l = (0.35 * np.sin(2 * math.pi * 80 * t)).astype(np.float32)
            bass_r = (0.35 * np.sin(2 * math.pi * 80 * t + 0.05)).astype(np.float32)
            sf.write(
                str(stems_dir / "song_bass.wav"),
                np.vstack([bass_l, bass_r]).T,
                sr,
                subtype="FLOAT",
            )

            cfg = base_config()
            # Exercise the sidechain path too — low_band mode pulls in split_low_high.
            cfg["sidechain"] = {
                "enabled": True,
                "trigger": "drums",
                "targets": ["bass"],
                "amount": 0.2,
                "attack_ms": 5.0,
                "release_ms": 80.0,
                "mode": "low_band",
                "low_band_hz": 150.0,
            }
            cfg["buses"]["bass"] = {
                "target_rms_dbfs": -19.0,
                "gain_db": 0.0,
                "pan": 0.0,
                "stereo_width": 1.0,
                "mono_below_hz": 150.0,
            }

            files = sorted(stems_dir.glob("*.wav"))
            instance = mixer.Mixer(
                files=files,
                cfg=cfg,
                sr_cli=None,
                chunk_samples=4096,
                reference=None,
            )
            instance.process_stems()
            instance.build_buses()
            instance.apply_sidechain()
            instance.render_mix()
            instance.master_chain()

            out_path = tmp_path / "mix.wav"
            instance.save(out_path, bitdepth=24)
            report_path = instance.save_report(out_path)

            # Assert on saved artifacts before the tempdir is torn down.
            self.assertTrue(out_path.exists())
            self.assertGreater(out_path.stat().st_size, 0)
            self.assertTrue(report_path.exists())
            report_text = report_path.read_text(encoding="utf-8")
            self.assertIn("Stem Mixer Report", report_text)
            self.assertIn("vocals", report_text)
            self.assertIn("drums", report_text)
            self.assertIn("bass", report_text)

            # Round-trip: the saved WAV must read back at the right shape.
            written, written_sr = sf.read(str(out_path), always_2d=True)
            self.assertEqual(written_sr, sr)
            self.assertEqual(written.shape[1], 2)

        self.assertIsNotNone(instance.mix)
        ceiling_amp = mixer.db_to_amp(-1.0)
        self.assertLessEqual(float(np.max(np.abs(instance.mix))), ceiling_amp + 1e-4)
        self.assertEqual(set(instance.buses.keys()), {"vocals", "drums", "bass"})
        self.assertEqual({s.role for s in instance.stems}, {"vocals", "drums", "bass"})
        self.assertIn("master_limiter", instance.report)
        self.assertLessEqual(
            instance.report["master_limiter"]["post_peak_dbfs"], -1.0 + 1e-3
        )


class ReferenceCacheTests(unittest.TestCase):
    """The reference audio file is read at most once across the master chain."""

    def test_reference_read_once_when_both_consumers_active(self):
        cfg = base_config()
        # Activate both reference consumers: tonal-balance report + LUFS targeting.
        cfg["master"]["reference_match"]["tonal_balance_mode"] = "report"

        sr = cfg["sample_rate"]
        t = np.arange(sr) / sr
        library = {
            "song_vocal.wav": np.vstack(
                [0.2 * np.sin(2 * math.pi * 440 * t)] * 2
            ).astype(np.float32),
            "song_drum.wav": np.vstack([0.4 * np.sin(2 * math.pi * 60 * t)] * 2).astype(
                np.float32
            ),
            "song_bass.wav": np.vstack(
                [0.35 * np.sin(2 * math.pi * 80 * t)] * 2
            ).astype(np.float32),
            "ref.wav": np.vstack([0.3 * np.sin(2 * math.pi * 200 * t)] * 2).astype(
                np.float32
            ),
        }

        ref_reads = 0

        def counting_read(path, target_sr):
            nonlocal ref_reads
            if Path(path).name == "ref.wav":
                ref_reads += 1
            return library[Path(path).name], target_sr

        with mock.patch.object(
            mixer, "read_audio_file", side_effect=counting_read
        ), mock.patch.object(
            mixer, "run_board", side_effect=lambda audio, board, sr, chunk: audio
        ), mock.patch.object(
            mixer, "Compressor", side_effect=lambda **kwargs: object()
        ), mock.patch.object(
            mixer, "HighpassFilter", side_effect=lambda *args, **kwargs: object()
        ), mock.patch.object(
            mixer, "HighShelfFilter", side_effect=lambda *args, **kwargs: object()
        ), mock.patch.object(
            mixer, "PeakFilter", side_effect=lambda *args, **kwargs: object()
        ):
            instance = mixer.Mixer(
                files=[
                    Path("song_vocal.wav"),
                    Path("song_drum.wav"),
                    Path("song_bass.wav"),
                ],
                cfg=cfg,
                sr_cli=None,
                chunk_samples=4096,
                reference=Path("ref.wav"),
            )
            instance.process_stems()
            instance.build_buses()
            instance.render_mix()
            instance.master_chain()

        # Both `_apply_reference_tonal_balance` (mode=report) and
        # `_apply_loudness_and_reference` (LUFS) hit the reference path —
        # without caching this would be 2.
        self.assertEqual(ref_reads, 1)


class PanLawTests(unittest.TestCase):
    """Equal-power pan: cos/sin gains, constant L²+R² across pan positions."""

    def setUp(self):
        sr = 48000
        t = np.arange(sr // 4) / sr
        tone = (0.5 * np.sin(2 * math.pi * 440 * t)).astype(np.float32)
        self.mono = np.vstack([tone, tone])  # mono content duplicated to L/R

    def test_center_uses_root_two_over_two_gains(self):
        out = mixer.apply_pan(self.mono, 0.0)
        expected = math.sqrt(0.5)
        np.testing.assert_allclose(out[0], self.mono[0] * expected, atol=1e-6)
        np.testing.assert_allclose(out[1], self.mono[1] * expected, atol=1e-6)
        # The new behavior is intentional: pan=0 is no longer a no-op.
        self.assertFalse(np.array_equal(out, self.mono))

    def test_summed_power_constant_across_pan_positions(self):
        # cos²θ + sin²θ = 1 → for mono-duplicated input, ||L||² + ||R||² is
        # constant for any pan. This is the defining equal-power property.
        energies = [
            float(np.sum(mixer.apply_pan(self.mono, p) ** 2))
            for p in (-1.0, -0.5, -0.15, 0.0, 0.15, 0.5, 1.0)
        ]
        spread = max(energies) - min(energies)
        self.assertLess(spread, 1e-6 * energies[0])

    def test_hard_pans_silence_opposite_channel(self):
        left = mixer.apply_pan(self.mono, -1.0)
        right = mixer.apply_pan(self.mono, 1.0)
        self.assertLess(float(np.max(np.abs(left[1]))), 1e-6)
        self.assertLess(float(np.max(np.abs(right[0]))), 1e-6)
        # The driven channel keeps full original amplitude.
        np.testing.assert_allclose(left[0], self.mono[0], atol=1e-6)
        np.testing.assert_allclose(right[1], self.mono[1], atol=1e-6)

    def test_non_stereo_input_passes_through(self):
        mono_1d = self.mono[0]
        out = mixer.apply_pan(mono_1d, 0.5)
        np.testing.assert_array_equal(out, mono_1d)


class RoleDetectionTests(unittest.TestCase):
    """Token-aware role detection: substrings inside other words must not match."""

    def setUp(self):
        # Mirrors config.yaml's stem_detection block.
        self.det = {
            "vocals": ["vox", "vocal", "lead", "singer"],
            "drums": ["drum", "drums", "kit", "percussion"],
            "bass": ["bass", "sub"],
            "guitar": ["gtr", "guitar"],
            "keys": ["keys", "piano", "synth", "pad", "rhodes", "organ"],
        }

    def _detect(self, name: str) -> str:
        return mixer.Stem._detect_role(Path(name), self.det)

    def test_classic_filenames_still_detect(self):
        self.assertEqual(self._detect("song_vocals_lead.wav"), "vocals")
        self.assertEqual(self._detect("song_drums_kick.wav"), "drums")
        self.assertEqual(self._detect("song_bass.wav"), "bass")
        self.assertEqual(self._detect("song_gtr_left.wav"), "guitar")
        self.assertEqual(self._detect("song_piano.wav"), "keys")

    def test_substring_collisions_no_longer_misclassify(self):
        # Pre-fix: "sub" matched submix → bass; "pad" matched padded_drums → keys.
        self.assertEqual(self._detect("submix.wav"), "default")
        self.assertEqual(self._detect("padded_drums.wav"), "drums")
        # subtle_synth still legitimately matches keys (via "synth"), just no longer via "sub".
        self.assertEqual(self._detect("subtle_synth.wav"), "keys")

    def test_plural_singular_tolerance(self):
        # Detection key "vocal" matches a "vocals.wav" filename even though the
        # token is plural; same for "drum" against "drums.wav".
        self.assertEqual(self._detect("vocals.wav"), "vocals")
        self.assertEqual(self._detect("drums.wav"), "drums")
        # Reverse direction: "keys" key matches a "key.wav" filename.
        self.assertEqual(self._detect("key.wav"), "keys")

    def test_camelcase_filenames_split(self):
        self.assertEqual(self._detect("SongVocals.wav"), "vocals")
        self.assertEqual(self._detect("KickDrum.wav"), "drums")

    def test_letter_digit_boundary_split(self):
        self.assertEqual(self._detect("Vocal01.wav"), "vocals")
        self.assertEqual(self._detect("drum_take_2.wav"), "drums")

    def test_unknown_filename_returns_default(self):
        self.assertEqual(self._detect("foo_bar.wav"), "default")
        self.assertEqual(self._detect("submix.wav"), "default")

    def test_words_ending_in_s_are_not_stripped(self):
        # "bass" and "rhodes" end in s but are not plurals.
        self.assertEqual(self._detect("bas.wav"), "default")
        self.assertEqual(self._detect("rhode.wav"), "default")
        self.assertEqual(self._detect("bass.wav"), "bass")
        self.assertEqual(self._detect("rhodes.wav"), "keys")


class ProcessingFixTests(unittest.TestCase):
    def test_run_board_chunking_matches_single_process(self):
        sr = 48000
        n = sr
        t = np.arange(n) / sr
        tone = (0.5 * np.sin(2 * math.pi * 220 * t)).astype(np.float32)
        audio = np.vstack([tone, tone * 0.8])
        plugins = lambda: [
            mixer.HighpassFilter(80.0),
            mixer.Compressor(
                threshold_db=-20.0, ratio=4.0, attack_ms=5.0, release_ms=200.0
            ),
        ]
        chunked = mixer.run_board(audio, plugins(), sr, chunk_samples=128)
        one_shot = mixer.Pedalboard(plugins()).process(
            np.ascontiguousarray(audio.T), sr
        )
        self.assertEqual(chunked.shape, audio.shape)
        self.assertLess(float(np.max(np.abs(chunked - one_shot.T))), 1e-5)

    def test_run_board_preserves_buffered_effect_tail(self):
        from pedalboard import PitchShift

        sr = 48000
        t = np.arange(sr) / sr
        frequencies = np.array([[440], [880]])
        audio = (0.1 * np.sin(2 * np.pi * frequencies * t)).astype(np.float32)
        expected = mixer.Pedalboard([PitchShift(semitones=4.0)]).process(audio, sr)
        rendered = mixer.run_board(audio, [PitchShift(semitones=4.0)], sr, 1000)

        self.assertEqual(rendered.shape, audio.shape)
        self.assertGreater(float(np.linalg.norm(rendered[:, -500:])), 0.1)
        np.testing.assert_allclose(rendered, expected, atol=1e-5)

    def test_multiband_bands_sum_to_input(self):
        sr = 48000
        rng = np.random.default_rng(0)
        y = rng.standard_normal((2, sr)).astype(np.float32) * 0.1
        bands = mixer.split_into_bands(y, [100.0, 500.0, 2000.0, 8000.0], sr)
        recon = np.sum(np.stack(bands), axis=0)
        self.assertEqual(len(bands), 5)
        self.assertLess(float(np.max(np.abs(recon - y))), 1e-4)

    def test_parallel_blend_uses_pre_compressor_audio(self):
        sr = 48000
        n = sr
        t = np.arange(n) / sr
        # Loud burst then a quiet tail, so the serial compressor and the
        # crushed copy land in different places.
        env = np.where(t < 0.4, 0.8, 0.05).astype(np.float32)
        tone = (env * np.sin(2 * math.pi * 220 * t)).astype(np.float32)
        audio = np.vstack([tone, tone])
        cfg = {
            "hpf_hz": 20.0,
            "stereo_width": 1.0,
            "eq_peaks": [],
            "compressor": {
                "threshold_db": -40.0,
                "ratio": 20.0,
                "attack_ms": 1.0,
                "release_ms": 50.0,
                "makeup_db": 0.0,
            },
            "parallel_comp_blend": 1.0,
            "deesser": {"mode": "off"},
        }
        stem = mixer.Stem.__new__(mixer.Stem)
        stem.path = Path("drums.wav")
        stem.sr = sr
        stem.role = "drums"
        stem.cfg = cfg
        stem.audio = audio.copy()
        stem.stats = {}
        stem.diagnostics = []
        stem.process(chunk_samples=4096)

        filtered = mixer.run_board(
            audio, [mixer.HighpassFilter(20.0)], sr, chunk_samples=4096
        )
        crushed = mixer.run_board(
            filtered,
            [
                mixer.Compressor(
                    threshold_db=mixer.PARALLEL_COMP_THRESHOLD_DB,
                    ratio=mixer.PARALLEL_COMP_RATIO,
                    attack_ms=mixer.PARALLEL_COMP_ATTACK_MS,
                    release_ms=mixer.PARALLEL_COMP_RELEASE_MS,
                )
            ],
            sr,
            chunk_samples=4096,
        )
        serial = mixer.run_board(
            filtered,
            [
                mixer.Compressor(
                    threshold_db=-40.0, ratio=20.0, attack_ms=1.0, release_ms=50.0
                )
            ],
            sr,
            chunk_samples=4096,
        )
        crushed_after_serial = mixer.run_board(
            serial,
            [
                mixer.Compressor(
                    threshold_db=mixer.PARALLEL_COMP_THRESHOLD_DB,
                    ratio=mixer.PARALLEL_COMP_RATIO,
                    attack_ms=mixer.PARALLEL_COMP_ATTACK_MS,
                    release_ms=mixer.PARALLEL_COMP_RELEASE_MS,
                )
            ],
            sr,
            chunk_samples=4096,
        )
        self.assertLess(float(np.max(np.abs(stem.audio - crushed))), 1e-4)
        self.assertGreater(
            float(np.max(np.abs(crushed - crushed_after_serial))), 1e-3
        )

    def test_loudness_skips_short_mix(self):
        cfg = base_config()
        instance = mixer.Mixer(
            files=[], cfg=cfg, sr_cli=48000, chunk_samples=4096, reference=None
        )
        instance.mix = np.zeros((2, 1000), dtype=np.float32)
        instance._apply_loudness_and_reference()
        instance._apply_final_limiter()
        self.assertFalse(np.isnan(instance.mix).any())
        self.assertTrue(
            any("shorter than 400 ms" in diag for diag in instance.report["diagnostics"])
        )
        self.assertTrue(math.isnan(instance.report["master_lufs"]["pre"]))

    def test_empty_audio_levels_are_finite(self):
        empty = np.zeros((2, 0), dtype=np.float32)
        self.assertTrue(math.isfinite(mixer.calc_peak_dbfs(empty)))
        self.assertTrue(math.isfinite(mixer.calc_rms_dbfs(empty)))
        self.assertEqual(mixer.envelope_follower(empty[0], 48000, 1.0, 10.0).size, 0)

    def test_spectral_tilt_gives_each_octave_one_vote(self):
        sr = 48000
        n = sr * 4
        rng = np.random.default_rng(0)
        white = rng.standard_normal(n).astype(np.float64)
        spec = np.fft.rfft(white)
        freqs = np.fft.rfftfreq(n, d=1.0 / sr)
        octaves = np.log2(np.maximum(freqs, 20.0) / 1000.0)

        def shaped(db_per_octave: float) -> np.ndarray:
            gain = np.power(10.0, (db_per_octave * octaves) / 20.0)
            gain[0] = 0.0
            y = np.fft.irfft(spec * gain, n=n).astype(np.float32)
            peak = float(np.max(np.abs(y))) + 1e-9
            y = (0.2 * y / peak).astype(np.float32)
            return np.vstack([y, y])

        white_tilt = mixer.compute_spectral_tilt(shaped(0.0), sr)
        dark_tilt = mixer.compute_spectral_tilt(shaped(-4.0), sr)
        bright_tilt = mixer.compute_spectral_tilt(shaped(4.0), sr)
        self.assertLess(abs(white_tilt), 1.5)
        self.assertLess(dark_tilt, -2.0)
        self.assertGreater(bright_tilt, 2.0)

    def test_validate_config_rejects_nyquist_and_missing_threshold(self):
        cfg = base_config()
        cfg["chains"]["default"]["eq_peaks"] = [
            {"freq": 30000.0, "gain_db": 1.0, "q": 1.0}
        ]
        with self.assertRaises(ValueError):
            mixer.validate_config(cfg)

        cfg = base_config()
        cfg["chains"]["default"]["compressor"] = {"ratio": 2.0, "attack_ms": 10.0, "release_ms": 80.0}
        with self.assertRaises(ValueError):
            mixer.validate_config(cfg)

        cfg = base_config()
        cfg["master"]["hpf_hz"] = 40000.0
        with self.assertRaises(ValueError):
            mixer.validate_config(cfg)

    def test_yaml_unquoted_off_is_coerced(self):
        cfg = base_config()
        cfg["chains"]["vocals"]["deesser"]["mode"] = False
        cfg["master"]["reference_match"]["tonal_balance_mode"] = False
        normalized = mixer.normalize_config(cfg)
        self.assertEqual(normalized["chains"]["vocals"]["deesser"]["mode"], "off")
        self.assertEqual(
            normalized["master"]["reference_match"]["tonal_balance_mode"], "off"
        )
        mixer.validate_config(normalized)

    def test_shipped_configs_validate(self):
        root = Path(__file__).resolve().parents[1]
        for name in (
            "config.yaml",
            "config_with_deesser.yaml",
            "config_cleaner_headroom.yaml",
            "config_debug_no_deesser.yaml",
        ):
            mixer.load_config(root / name)

    def test_list_stem_files_is_case_insensitive(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "Vocal.WAV").write_bytes(b"")
            (folder / "notes.txt").write_bytes(b"")
            (folder / "room.FLAC").write_bytes(b"")
            found = [path.name for path in mixer.list_stem_files(folder)]
            self.assertCountEqual(found, ["Vocal.WAV", "room.FLAC"])
            with self.assertRaises(SystemExit):
                mixer.list_stem_files(folder / "missing")


class CliRegressionTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.stems = self.root / "stems"
        self.stems.mkdir()
        self.output = self.root / "mix.wav"
        self.config = Path(__file__).resolve().parents[1] / "config.yaml"

    def write_tone(self, path, frames=24000):
        samples = 0.1 * np.sin(2 * np.pi * 440 * np.arange(frames) / 48000)
        sf.write(path, samples, 48000)

    def run_mixer(self, *extra, output=None):
        args = [
            "stem_mixer_oop.py",
            "--in", str(self.stems),
            "--config", str(self.config),
            "--out", str(output if output is not None else self.output),
            *extra,
        ]
        with mock.patch("sys.argv", args), mock.patch("builtins.print"):
            mixer.main()

    def test_output_cannot_overwrite_stem_or_reference(self):
        stem = self.stems / "vocal.wav"
        reference = self.root / "reference.wav"
        for source in (stem, reference):
            self.write_tone(source)
        for source in (stem, reference):
            with self.subTest(source=source.name):
                original = source.read_bytes()
                alias = self.stems / ".." / source.relative_to(self.root)
                with self.assertRaisesRegex(SystemExit, "would overwrite an input"):
                    self.run_mixer("--reference", str(reference), output=alias)
                self.assertEqual(source.read_bytes(), original)

    def test_sample_rate_override_is_used_for_validation_and_rendering(self):
        self.write_tone(self.stems / "vocal.wav")
        with self.assertRaisesRegex(SystemExit, r"deesser\.frequency_hz.*6000\.0 Hz"):
            self.run_mixer("--sr", "12000")
        self.assertFalse(self.output.exists())

        self.run_mixer("--sr", "24000")
        self.assertEqual(sf.info(self.output).samplerate, 24000)

    def test_empty_vocal_does_not_prevent_rendering_other_stems(self):
        self.write_tone(self.stems / "vocal.wav", frames=0)
        self.write_tone(self.stems / "guitar.wav")

        self.run_mixer("--sr", "24000")

        output, _ = sf.read(self.output)
        self.assertEqual(output.shape, (12000, 2))
        self.assertGreater(float(np.max(np.abs(output))), 0.0)
        report = self.root / "mix_report.txt"
        self.assertIn("vocal.wav: input is empty", report.read_text(encoding="utf-8"))

    def test_short_vocal_renders_through_builtin_crossover(self):
        stem = self.stems / "vocal.wav"
        for frames in (1, 2, 15):
            with self.subTest(frames=frames):
                sf.write(stem, np.linspace(0.1, 0.2, frames), 48000)
                self.run_mixer("--chunk_samples", "2")
                output, _ = sf.read(self.output)
                self.assertEqual(output.shape, (frames, 2))
                self.assertTrue(np.isfinite(output).all())
                self.assertGreater(float(np.max(np.abs(output))), 0.0)
                np.testing.assert_array_equal(output[:, 0], output[:, 1])

    def test_sparse_effect_settings_match_explicit_defaults(self):
        self.write_tone(self.stems / "vocal.wav")
        self.config = self.root / "custom.yaml"
        chain = {
            "eq_peaks": [{"freq": 200, "gain_db": -1}],
            "compressor": {"threshold_db": -20},
        }
        master = {"compressor": {"threshold_db": -14}}
        config = {"sample_rate": 48000, "chains": {"default": chain}, "master": master}
        self.config.write_text(mixer.yaml.safe_dump(config), encoding="utf-8")
        self.run_mixer()
        sparse, _ = sf.read(self.output)

        chain["eq_peaks"][0]["q"] = 1.0
        for settings in (chain, master):
            settings["compressor"].update(ratio=1.0, attack_ms=1.0, release_ms=1.0)
        self.config.write_text(mixer.yaml.safe_dump(config), encoding="utf-8")
        self.run_mixer()
        np.testing.assert_array_equal(sparse, sf.read(self.output)[0])

    def test_output_cannot_overwrite_reference_inside_input_directory(self):
        reference = self.stems / "reference.wav"
        self.write_tone(self.stems / "vocal.wav")
        self.write_tone(reference)
        original = reference.read_bytes()
        with self.assertRaisesRegex(SystemExit, "would overwrite an input"):
            self.run_mixer("--reference", str(reference), output=reference)
        self.assertEqual(reference.read_bytes(), original)


class ReferenceExclusionTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.stems = self.root / "stems"
        self.stems.mkdir()
        self.output = self.root / "mix.wav"
        self.config = Path(__file__).resolve().parents[1] / "config.yaml"

    def write_tone(self, path, frames=24000):
        samples = 0.1 * np.sin(2 * np.pi * 440 * np.arange(frames) / 48000)
        sf.write(path, samples, 48000)

    def run_mixer(self, *extra, output=None):
        args = [
            "stem_mixer_oop.py",
            "--in", str(self.stems),
            "--config", str(self.config),
            "--out", str(output if output is not None else self.output),
            *extra,
        ]
        with mock.patch("sys.argv", args), mock.patch("builtins.print"):
            mixer.main()

    def _stem_names(self, reference):
        return [
            path.name
            for path in mixer.exclude_reference_stem(
                mixer.list_stem_files(self.stems), reference
            )
        ]

    def test_reference_identity_covers_relative_paths_and_aliases(self):
        reference = self.stems / "reference.wav"
        self.write_tone(reference)
        self.write_tone(self.stems / "vocal.wav")
        self.write_tone(self.stems / "reference_bed.wav")
        discovered = ["reference.wav", "reference_bed.wav", "vocal.wav"]

        self.assertEqual(
            self._stem_names(None),
            discovered,
        )
        outside = self.root / "favorite_mix.wav"
        self.write_tone(outside)
        self.assertEqual(self._stem_names(outside), discovered)

        relative = Path(os.path.relpath(reference))
        dotted = self.stems / ".." / self.stems.name / reference.name
        for alias in (reference, relative, dotted):
            with self.subTest(alias=str(alias)):
                self.assertEqual(
                    self._stem_names(alias),
                    ["reference_bed.wav", "vocal.wav"],
                )

        cased = reference.with_name("Reference.WAV")
        if cased.exists():
            self.assertEqual(
                self._stem_names(cased),
                ["reference_bed.wav", "vocal.wav"],
            )

    def test_reference_hardlink_is_excluded_when_supported(self):
        reference = self.stems / "reference.wav"
        alias = self.stems / "reference_alias.wav"
        self.write_tone(reference)
        self.write_tone(self.stems / "vocal.wav")
        try:
            os.link(reference, alias)
        except OSError as exc:
            self.skipTest(f"hard links are not supported here: {exc}")

        self.assertEqual(self._stem_names(reference), ["vocal.wav"])
        self.assertEqual(self._stem_names(alias), ["vocal.wav"])

    def test_reference_symlink_is_excluded_when_supported(self):
        reference = self.stems / "reference.wav"
        alias = self.stems / "reference_link.wav"
        self.write_tone(reference)
        self.write_tone(self.stems / "vocal.wav")
        try:
            alias.symlink_to(reference)
        except OSError as exc:
            self.skipTest(f"symlinks are not supported here: {exc}")

        self.assertEqual(self._stem_names(reference), ["vocal.wav"])
        self.assertEqual(self._stem_names(alias), ["vocal.wav"])

    def test_render_excludes_reference_inside_input_directory(self):
        self.write_tone(self.stems / "vocal.wav")
        self.write_tone(self.stems / "reference_bed.wav")
        reference = self.stems / "reference.wav"
        loud = 0.8 * np.sin(2 * np.pi * 880 * np.arange(24000) / 48000)
        sf.write(reference, loud, 48000)

        inside_out = self.root / "inside.wav"
        relative = Path(os.path.relpath(reference))
        self.run_mixer("--reference", str(relative), output=inside_out)
        report = (self.root / "inside_report.txt").read_text(encoding="utf-8")
        self.assertIn("- vocal.wav -> role=", report)
        self.assertIn("- reference_bed.wav -> role=", report)
        self.assertNotRegex(report, r"(?m)^- reference\.wav ->")
        inside_audio, _ = sf.read(inside_out)
        self.assertTrue(np.isfinite(inside_audio).all())
        self.assertGreater(float(np.max(np.abs(inside_audio))), 0.0)

        moved = self.root / "favorite_mix.wav"
        reference.replace(moved)
        outside_out = self.root / "outside.wav"
        self.run_mixer("--reference", str(moved), output=outside_out)
        np.testing.assert_array_equal(inside_audio, sf.read(outside_out)[0])

    def test_analyze_only_excludes_reference_alias(self):
        self.write_tone(self.stems / "vocal.wav")
        reference = self.stems / "reference.wav"
        self.write_tone(reference)
        alias = self.stems / ".." / self.stems.name / reference.name
        output = self.root / "analysis.wav"
        self.run_mixer(
            "--analyze-only", "--reference", str(alias), output=output
        )
        self.assertFalse(output.exists())
        report = (self.root / "analysis_report.txt").read_text(encoding="utf-8")
        self.assertIn("- vocal.wav -> role=", report)
        self.assertNotRegex(report, r"(?m)^- reference\.wav ->")

    def test_excluding_reference_can_leave_no_stems(self):
        reference = self.stems / "reference.wav"
        self.write_tone(reference)
        for extra in ((), ("--analyze-only",)):
            with self.subTest(analyze_only=bool(extra)):
                with self.assertRaisesRegex(
                    SystemExit,
                    "No stems left after excluding the reference file",
                ):
                    self.run_mixer("--reference", str(reference), *extra)
                self.assertFalse(self.output.exists())
                self.assertFalse((self.root / "mix_report.txt").exists())


if __name__ == "__main__":
    unittest.main()

"""Unit tests for TunSwitch core preprocessing, scheduling, data repair, and PyTorch modules."""

from __future__ import annotations

import csv
import importlib.util
import tempfile
import unittest
from pathlib import Path

from tunswitch.data.prepare import (
    _classify_csv,
    is_riff_wav,
    rebase_manifest_paths,
    resolve_audio_path,
)
from tunswitch.decoding.ctc_decode import load_unigrams_from_arpa
from tunswitch.evaluation.error_analysis import classify_word_script
from tunswitch.preprocessing.augment import speed_to_resample_ratio
from tunswitch.preprocessing.text import CharTokenizer, has_digits, normalize_text
from tunswitch.training.scheduler import NewBobScheduler

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_TRANSFORMERS = importlib.util.find_spec("transformers") is not None
HAS_JIWER = importlib.util.find_spec("jiwer") is not None
HAS_PANDAS = importlib.util.find_spec("pandas") is not None

SAMPLE_SB_LABEL_ENCODER = """'ب' => 38
'ا' => 1
'ه' => 2
'ي' => 3
'و' => 4
'ن' => 5
'أ' => 6
' ' => 7
'م' => 8
'ش' => 9
'ل' => 10
'س' => 11
'ت' => 12
'د' => 13
'ر' => 14
'ى' => 15
'ح' => 16
'ط' => 17
'ع' => 18
'ك' => 19
'ف' => 20
'ق' => 21
'آ' => 22
'ة' => 23
'ج' => 24
'ض' => 25
'ز' => 26
'ص' => 27
'إ' => 28
'ث' => 29
'خ' => 30
'ڨ' => 31
'ذ' => 32
'ظ' => 33
'ء' => 34
'غ' => 35
'ئ' => 36
'ؤ' => 37
'<blank>' => 0
1 => 39
================
'starting_index' => 0
'unk_label' => 1
'blank_label' => '<blank>'
"""


class TestTextPreprocessing(unittest.TestCase):
    def test_normalize_preserves_hamza_taa_marbuta_gaf_and_french(self) -> None:
        raw = "أَهْلاً بِكُمْ! إِيمَانْ، آكِلْ، سُؤَالْ، مَسْئُولْ، شَيْءْ، مَدْرَسَةْ، ڨَفْصَةْ Café?!"
        norm = normalize_text(raw)
        self.assertEqual(
            norm,
            "أهلا بكم إيمان آكل سؤال مسئول شيء مدرسة ڨفصة café",
        )

    def test_normalize_strips_tatweel_and_punctuation(self) -> None:
        self.assertEqual(normalize_text("مـــرحبا... Hello, world!"), "مرحبا hello world")

    def test_has_digits_ascii_and_arabic_indic(self) -> None:
        self.assertTrue(has_digits("عام 2024"))
        self.assertTrue(has_digits("الساعة ٥"))
        self.assertTrue(has_digits("شماره ۱۲"))
        self.assertFalse(has_digits("من فضلك bonjour"))

    def test_char_tokenizer_roundtrip_and_ctc_collapse(self) -> None:
        tok = CharTokenizer().fit(["مرحبا bonjour"])
        self.assertEqual(tok.blank_id, 0)
        self.assertEqual(tok.pyctcdecode_labels()[0], "")
        self.assertEqual(tok.pyctcdecode_labels()[tok.unk_id], "1")

        encoded = tok.encode("مرحبا bonjour")
        self.assertEqual(tok.decode(encoded), "مرحبا bonjour")

        # Simulate CTC frame emissions with repeats and blanks
        m_id = tok.token_to_idx["م"]
        r_id = tok.token_to_idx["ر"]
        ctc_frames = [0, m_id, m_id, 0, r_id, r_id, 0]
        self.assertEqual(tok.decode(ctc_frames, collapse_ctc=True), "مر")

        with tempfile.TemporaryDirectory() as tmp:
            vocab_file = Path(tmp) / "vocab.json"
            tok.save(vocab_file)
            loaded = CharTokenizer.load(vocab_file)
            self.assertEqual(loaded.idx_to_token, tok.idx_to_token)

    def test_speechbrain_label_encoder_parser(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            le_path = Path(tmp) / "label_encoder.txt"
            le_path.write_text(SAMPLE_SB_LABEL_ENCODER, encoding="utf-8")
            tok = CharTokenizer.from_speechbrain_label_encoder(le_path)
            self.assertEqual(tok.vocab_size, 40)
            self.assertEqual(tok.blank_id, 0)
            self.assertEqual(tok.token_to_idx[" "], 7)
            self.assertEqual(tok.token_to_idx["ڨ"], 31)
            self.assertEqual(tok.unk_id, 39)
            self.assertEqual(tok.pyctcdecode_labels()[0], "")
            self.assertEqual(tok.pyctcdecode_labels()[39], "1")


class TestSchedulerAndDataHelpers(unittest.TestCase):
    def test_newbob_scheduler_decay_and_state(self) -> None:
        sched = NewBobScheduler(initial_lr=1.0, annealing_factor=0.8, improvement_threshold=0.01, patient=0)
        self.assertAlmostEqual(sched.step(0.50), 1.0)
        # Significant improvement -> no decay
        self.assertAlmostEqual(sched.step(0.45), 1.0)
        # No improvement -> decays by 0.8
        self.assertAlmostEqual(sched.step(0.45), 0.8)

        state = sched.state_dict()
        restored = NewBobScheduler(initial_lr=0.1, annealing_factor=0.5)
        restored.load_state_dict(state)
        self.assertAlmostEqual(restored.lr, 0.8)
        self.assertAlmostEqual(restored.best_metric, 0.45)

    def test_classify_word_script(self) -> None:
        self.assertEqual(classify_word_script("مرحبا"), "arabic")
        self.assertEqual(classify_word_script("bonjour"), "latin")
        self.assertEqual(classify_word_script("café"), "latin")
        self.assertEqual(classify_word_script("123", tag="FR"), "latin")
        self.assertEqual(classify_word_script("test", tag="AR"), "arabic")

    def test_is_riff_wav_magic_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            riff_file = Path(tmp) / "valid.wav"
            riff_file.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")
            webm_file = Path(tmp) / "fake_webm.wav"
            webm_file.write_bytes(b"\x1a\x45\xdf\xa3webm_header")
            self.assertTrue(is_riff_wav(riff_file))
            self.assertFalse(is_riff_wav(webm_file))

    def test_resolve_audio_path_colon_fix(self) -> None:
        index = {"clip_12_34.wav": "/data/to/clip_12_34.wav"}
        self.assertEqual(resolve_audio_path("to/clip_12:34.wav", index), "/data/to/clip_12_34.wav")
        self.assertIsNone(resolve_audio_path("cs/missing_clip.wav", index))

    def test_rebase_manifest_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            manifests_dir = tmp_path / "manifests"
            manifests_dir.mkdir()
            audio_root = tmp_path / "mounted" / "extracted"
            clip1 = audio_root / "TunSwitchCS" / "a.wav"
            clip2 = audio_root / "TunSwitchTO" / "b.wav"
            clip1.parent.mkdir(parents=True)
            clip2.parent.mkdir(parents=True)
            clip1.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")
            clip2.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")

            csv_file = manifests_dir / "train.csv"
            with csv_file.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["id", "wav", "rel_wav", "wrd"])
                writer.writeheader()
                writer.writerow(
                    {
                        "id": "1",
                        "wav": "/kaggle/working/data/raw/extracted/TunSwitchCS/a.wav",
                        "rel_wav": "TunSwitchCS/a.wav",
                        "wrd": "مرحبا",
                    }
                )
                writer.writerow(
                    {
                        "id": "2",
                        "wav": "/kaggle/working/data/raw/extracted/TunSwitchTO/b.wav",
                        "rel_wav": "",
                        "wrd": "bonjour",
                    }
                )

            stats = rebase_manifest_paths(manifests_dir, audio_root)
            self.assertEqual(stats["files_updated"], 1)
            self.assertEqual(stats["rows_rebased"], 2)
            self.assertEqual(stats["missing"], 0)

            with csv_file.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(Path(rows[0]["wav"]), clip1.resolve())
            self.assertEqual(Path(rows[1]["wav"]), clip2.resolve())
            self.assertTrue(Path(rows[0]["wav"]).exists())
            self.assertTrue(Path(rows[1]["wav"]).exists())

    def test_classify_csv(self) -> None:
        cases = {
            "data/raw/extracted/TunSwitchTO/train.csv": ("train", "to"),
            "data/raw/extracted/TunSwitchTO/dev.csv": ("dev", "to"),
            "data/raw/extracted/TunSwitchCS/train.csv": ("train", "cs"),
            "data/raw/extracted/TunSwitchCS/dev.csv": ("dev", "cs"),
            "data/raw/extracted/test_wavs/test_to.csv": ("test", "to"),
            "data/raw/extracted/test_wavs/test_cs.csv": ("test", "cs"),
            "data/raw/extracted/test_wavs/testTO.csv": ("test", "to"),
            "data/raw/extracted/test_wavs/testCS.csv": ("test", "cs"),
            "data/raw/extracted/taric_test.csv": None,
        }
        for path_str, expected in cases.items():
            with self.subTest(path=path_str):
                self.assertEqual(_classify_csv(Path(path_str)), expected)

    def test_speed_to_resample_ratio(self) -> None:
        self.assertEqual(speed_to_resample_ratio(0.95), (19, 20))
        self.assertEqual(speed_to_resample_ratio(1.05), (21, 20))

    def test_load_unigrams_from_arpa(self) -> None:
        sample_arpa = (
            "\\data\\\n"
            "ngram 1=5\n"
            "ngram 2=1\n\n"
            "\\1-grams:\n"
            "-5.0\t<unk>\t0\n"
            "0\t<s>\t-0.1\n"
            "-1.2\t</s>\t0\n"
            "-2.3\tمرحبا\t-0.2\n"
            "-2.5\tbonjour\t-0.1\n\n"
            "\\2-grams:\n"
            "-0.5\tمرحبا bonjour\n\n"
            "\\end\\\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            arpa_file = Path(tmp) / "tiny.arpa"
            arpa_file.write_text(sample_arpa, encoding="utf-8")
            self.assertEqual(load_unigrams_from_arpa(arpa_file), ["مرحبا", "bonjour"])


@unittest.skipUnless(HAS_TORCH and HAS_TRANSFORMERS, "torch and transformers required")
class TestPyTorchModels(unittest.TestCase):
    def test_wavlm_ctc_forward_backward_with_grad_ckpt(self) -> None:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from transformers import WavLMConfig
        from tunswitch.model.wavlm_ctc import TunSwitchWavLMCTC

        tiny_cfg = WavLMConfig(
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            intermediate_size=64,
            conv_dim=(16, 16, 16, 16, 16, 16, 16),
        )
        model = TunSwitchWavLMCTC(
            vocab_size=12,
            wavlm_config=tiny_cfg,
            freeze_feature_extractor=True,
            gradient_checkpointing=True,
            dnn_neurons=32,
            dropout=0.1,
            spec_augment=True,
        )
        model.train()
        self.assertFalse(model.wavlm.config.apply_spec_augment)
        wavs = torch.randn(2, 6400)
        wav_lens = torch.tensor([6400, 4800])
        logits, out_lens = model(wavs, waveform_lengths=wav_lens)
        self.assertEqual(logits.shape[0], 2)
        self.assertEqual(logits.shape[2], 12)

        log_probs = F.log_softmax(logits.float(), dim=-1)
        targets = torch.tensor([1, 2, 3, 4, 5], dtype=torch.long)
        target_lens = torch.tensor([3, 2], dtype=torch.long)
        loss = nn.CTCLoss(blank=0, zero_infinity=True)(
            log_probs.transpose(0, 1), targets, out_lens, target_lens
        )
        self.assertTrue(torch.isfinite(loss))
        loss.backward()

    def test_speechbrain_key_mapping(self) -> None:
        import torch
        from transformers import WavLMConfig
        from tunswitch.model.sb_loader import load_speechbrain_tunisian_checkpoint
        from tunswitch.model.wavlm_ctc import TunSwitchWavLMCTC

        tiny_cfg = WavLMConfig(
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=64,
            conv_dim=(16, 16, 16, 16, 16, 16, 16),
        )
        ref_model = TunSwitchWavLMCTC(
            vocab_size=40,
            wavlm_config=tiny_cfg,
            gradient_checkpointing=False,
            dnn_neurons=32,
        )
        sb_wav2vec = {f"model.{k}": v.clone() for k, v in ref_model.wavlm.state_dict().items()}
        sb_head = {}
        for k, v in ref_model.head.state_dict().items():
            if k.startswith("linear"):
                layer, attr = k.split(".")
                sb_head[f"0.{layer}.w.{attr}"] = v.clone()
            elif k.startswith("bn"):
                layer, _, attr = k.split(".")
                sb_head[f"0.{layer}.norm.{attr}"] = v.clone()
            elif k.startswith("ctc_lin."):
                attr = k.split(".")[1]
                sb_head[f"1.w.{attr}"] = v.clone()

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            torch.save(sb_wav2vec, tmp_dir / "wav2vec2.ckpt")
            torch.save(sb_head, tmp_dir / "model.ckpt")
            (tmp_dir / "label_encoder.txt").write_text(SAMPLE_SB_LABEL_ENCODER, encoding="utf-8")

            loaded_model, tok = load_speechbrain_tunisian_checkpoint(
                tmp_dir / "wav2vec2.ckpt",
                tmp_dir / "model.ckpt",
                tmp_dir / "label_encoder.txt",
                wavlm_config=tiny_cfg,
            )
            self.assertEqual(tok.vocab_size, 40)
            for k, v in ref_model.state_dict().items():
                self.assertTrue(torch.allclose(v, loaded_model.state_dict()[k]))

    def test_mixer_and_collate(self) -> None:
        import torch
        from tunswitch.data.dataset import LengthBucketBatchSampler, ctc_collate_fn
        from tunswitch.model.mixer import CodeSwitchedMixer, align_and_concat

        f1 = torch.randn(2, 20, 16)
        f2 = torch.randn(2, 25, 12)
        fused = align_and_concat([f1, f2])
        self.assertEqual(fused.shape, (2, 20, 28))

        mixer = CodeSwitchedMixer(input_dim=28, vocab_size=40, hidden_dim=16, num_layers=2)
        out = mixer(fused)
        self.assertEqual(out.shape, (2, 20, 40))

        sampler = LengthBucketBatchSampler([3.0, 1.0, 2.0, 4.0], batch_size=2, shuffle=False)
        self.assertEqual(list(sampler), [[1, 2], [0, 3]])

        batch = ctc_collate_fn([
            {"id": "1", "subset": "cs", "text": "ab", "waveform": torch.ones(100), "waveform_length": 100, "targets": torch.tensor([1, 2]), "target_length": 2, "lang_tags": "[]"},
            {"id": "2", "subset": "to", "text": "a", "waveform": torch.ones(60), "waveform_length": 60, "targets": torch.tensor([1]), "target_length": 1, "lang_tags": "[]"},
        ])
        self.assertEqual(batch["waveforms"].shape, (2, 100))
        self.assertEqual(batch["targets"].tolist(), [1, 2, 1])


@unittest.skipUnless(HAS_JIWER and HAS_PANDAS, "jiwer and pandas required")
class TestEvaluationMetrics(unittest.TestCase):
    def test_metrics_and_error_analysis(self) -> None:
        from tunswitch.evaluation.error_analysis import extract_top_substitutions, script_breakdown
        from tunswitch.evaluation.metrics import compute_asr_metrics

        refs = ["مرحبا bonjour", "صباح الخير"]
        hyps = ["مرحبا bonsoir", "صباح الخير"]
        m = compute_asr_metrics(refs, hyps)
        self.assertAlmostEqual(m["wer"], 0.25)
        self.assertAlmostEqual(m["ser"], 0.5)

        subs = extract_top_substitutions(refs, hyps)
        self.assertEqual(subs.iloc[0]["ref_word"], "bonjour")
        self.assertEqual(subs.iloc[0]["hyp_word"], "bonsoir")

        sb = script_breakdown(refs, hyps)
        self.assertEqual(set(sb["script"]), {"arabic", "latin"})


if __name__ == "__main__":
    unittest.main()

"""
Unit tests for services.py's multimodal functions (§3.4, §3.7). Uses fake
providers registered per test — no ML model is ever loaded.
"""

import io
from datetime import timedelta
from unittest import skipUnless
from unittest.mock import patch

from cryptography.fernet import Fernet
from django.db import IntegrityError, transaction
from django.test import SimpleTestCase, TestCase
from django.utils import timezone

from biometric.apps import BiometricConfig
from biometric.models import (
    BiometricAccessLog,
    BiometricConsent,
    BiometricErasure,
    BiometricRetentionPolicy,
    BiometricTemplate,
    BiometricVerification,
)
from biometric.dedup_source import BiometricCandidateSource
from biometric.providers.base import Extracted, FaceGeometry
from biometric.providers.device_reported import DeviceReportedMatcher
from biometric.providers.fake import FakeEmbeddingProvider, FakeMatcherProvider, _hash_to_vector
from biometric.quality import pillow_available
from biometric.registry import ProviderRegistry
from biometric.services import (
    ConsentRequiredError,
    QualityRefusedError,
    UnknownRiskProfileError,
    consolidate,
    enrol,
    erase_subject,
    fuse,
    identify,
    purge,
    templates_of,
    verify,
)
from biometric.signals import on_subject_merged

SUBJECT_MODEL = "individual.Individual"


class _MultimodalServiceTestCase(TestCase):
    """Saves/restores config + provider registry state used by get_provider()."""

    def setUp(self):
        super().setUp()
        self._cfg_snapshot = {
            "modalities": BiometricConfig.modalities,
            "template_key": BiometricConfig.template_key,
            "require_consent": BiometricConfig.require_consent,
            "dedup_threshold": BiometricConfig.dedup_threshold,
            "fusion": BiometricConfig.fusion,
            "vector_index": BiometricConfig.vector_index,
            "quality": BiometricConfig.quality,
            "risk_profiles": BiometricConfig.risk_profiles,
            "impersonation_probe": BiometricConfig.impersonation_probe,
            "audit": BiometricConfig.audit,
        }
        self._registry_snapshot = dict(ProviderRegistry._modality_registry)
        self._instances_snapshot = dict(ProviderRegistry._modality_instances)
        ProviderRegistry._modality_instances.clear()

        BiometricConfig.modalities = {
            "face": {"provider": "fake_embedding", "threshold": 0.68},
            "fingerprint": {"provider": "fake_matcher", "threshold": 50.0},
            "voice_device": {"provider": "device_reported", "threshold": 48},
        }
        BiometricConfig.template_key = None
        BiometricConfig.require_consent = False
        ProviderRegistry.register_modality("face", "fake_embedding", FakeEmbeddingProvider)
        ProviderRegistry.register_modality("fingerprint", "fake_matcher", FakeMatcherProvider)
        ProviderRegistry.register_modality("voice_device", "device_reported", DeviceReportedMatcher)

    def tearDown(self):
        super().tearDown()
        for key, value in self._cfg_snapshot.items():
            setattr(BiometricConfig, key, value)
        ProviderRegistry._modality_registry.clear()
        ProviderRegistry._modality_registry.update(self._registry_snapshot)
        ProviderRegistry._modality_instances.clear()
        ProviderRegistry._modality_instances.update(self._instances_snapshot)


class TestEnrol(_MultimodalServiceTestCase):

    def test_creates_active_template(self):
        template = enrol(SUBJECT_MODEL, "s1", "face", b"photo-bytes", actor="tester")

        self.assertTrue(template.is_active)
        self.assertEqual(template.subject_model, SUBJECT_MODEL)
        self.assertEqual(template.subject_id, "s1")
        self.assertEqual(template.kind, "embedding")
        self.assertFalse(template.encrypted)
        self.assertIsNotNone(template.vector)

    def test_supersedes_previous_active_row(self):
        first = enrol(SUBJECT_MODEL, "s1", "face", b"photo-1", actor="tester")
        second = enrol(SUBJECT_MODEL, "s1", "face", b"photo-2", actor="tester")

        first.refresh_from_db()
        self.assertIsNotNone(first.validity_to)
        self.assertIsNone(second.validity_to)
        self.assertEqual(
            BiometricTemplate.objects.filter(
                subject_model=SUBJECT_MODEL, subject_id="s1", modality="face", validity_to__isnull=True,
            ).count(),
            1,
        )

    def test_refuses_without_consent_when_required(self):
        BiometricConfig.require_consent = True
        with self.assertRaises(ConsentRequiredError):
            enrol(SUBJECT_MODEL, "s1", "face", b"photo", actor="tester")

    def test_allows_when_consent_granted(self):
        BiometricConfig.require_consent = True
        BiometricConsent.objects.create(
            subject_model=SUBJECT_MODEL, subject_id="s1", modality="face",
            granted=True, recorded_by="tester",
        )
        template = enrol(SUBJECT_MODEL, "s1", "face", b"photo", actor="tester")
        self.assertIsNotNone(template.id)

    def test_device_template_stored_as_given_not_extracted(self):
        device_extracted = Extracted(template=b"device-supplied-template")
        template = enrol(
            SUBJECT_MODEL, "s1", "voice_device", sample=b"unused",
            actor="tester", device_template=device_extracted,
        )
        self.assertEqual(template.template, b"device-supplied-template")
        self.assertEqual(template.kind, "template")

    def test_encrypts_at_rest_when_template_key_set(self):
        key = Fernet.generate_key()
        BiometricConfig.template_key = key

        plaintext_provider = FakeEmbeddingProvider()
        expected_vector = plaintext_provider.extract(b"photo").vector

        template = enrol(SUBJECT_MODEL, "s1", "face", b"photo", actor="tester")

        self.assertTrue(template.encrypted)
        self.assertNotEqual(template.vector, expected_vector)
        self.assertIsInstance(template.vector, str)


class TestVerify(_MultimodalServiceTestCase):

    def test_server_path_matches_and_records_audit(self):
        enrol(SUBJECT_MODEL, "s1", "face", b"reference-photo", actor="tester")

        result = verify(SUBJECT_MODEL, "s1", "face", sample=b"reference-photo", actor="tester")

        self.assertTrue(result.verified)
        self.assertEqual(result.origin, "server")
        self.assertEqual(result.modality, "face")
        self.assertEqual(
            BiometricVerification.objects.filter(subject_model=SUBJECT_MODEL, subject_id="s1").count(), 1,
        )
        row = BiometricVerification.objects.get(subject_model=SUBJECT_MODEL, subject_id="s1")
        self.assertEqual(row.origin, "server")
        self.assertTrue(row.verified)

    def test_server_path_no_templates_not_verified(self):
        result = verify(SUBJECT_MODEL, "no-templates", "face", sample=b"probe", actor="tester")
        self.assertFalse(result.verified)
        self.assertIsNone(result.confidence)

    def test_device_path_no_extraction_checks_score_against_threshold(self):
        result_pass = verify(
            SUBJECT_MODEL, "s1", "voice_device", device_score=60.0, actor="tester", device_id="tablet-1",
        )
        self.assertTrue(result_pass.verified)
        self.assertEqual(result_pass.origin, "device")

        result_fail = verify(SUBJECT_MODEL, "s1", "voice_device", device_score=10.0, actor="tester")
        self.assertFalse(result_fail.verified)

        self.assertEqual(
            BiometricVerification.objects.filter(subject_model=SUBJECT_MODEL, subject_id="s1", origin="device").count(),
            2,
        )

    def test_keeps_best_score_among_several_templates(self):
        enrol(SUBJECT_MODEL, "s1", "face", b"photo-a", actor="tester", position="left")
        enrol(SUBJECT_MODEL, "s1", "face", b"photo-b", actor="tester", position="right")

        # Probing with photo-a's exact bytes: the "left" template should win with score 1.0.
        result = verify(SUBJECT_MODEL, "s1", "face", sample=b"photo-a", actor="tester")
        self.assertAlmostEqual(result.confidence, 1.0, places=5)


class TestIdentify(_MultimodalServiceTestCase):

    def _make_template(self, subject_id, vector, metadata=None):
        return BiometricTemplate.objects.create(
            subject_model=SUBJECT_MODEL, subject_id=subject_id, modality="face",
            kind="embedding", vector=vector, provider="fake_embedding", model_name="",
            metadata=metadata or {},
        )

    def test_numpy_ranking_orders_by_similarity(self):
        self._make_template("close", [1.0, 0.0, 0.0])
        self._make_template("far", [0.0, 1.0, 0.0])

        matches = identify("face", vector=[1.0, 0.0, 0.0], top_k=5)

        self.assertEqual(matches[0].subject_id, "close")
        self.assertGreater(matches[0].score, matches[1].score)

    def test_scope_filters_on_metadata(self):
        self._make_template("in-scope", [1.0, 0.0], metadata={"cuvee_id": "A"})
        self._make_template("out-of-scope", [1.0, 0.0], metadata={"cuvee_id": "B"})

        matches = identify("face", vector=[1.0, 0.0], scope={"cuvee_id": "A"})

        subject_ids = {m.subject_id for m in matches}
        self.assertIn("in-scope", subject_ids)
        self.assertNotIn("out-of-scope", subject_ids)

    def test_self_exclusion(self):
        self._make_template("self", [1.0, 0.0])
        self._make_template("other", [1.0, 0.0])

        matches = identify("face", vector=[1.0, 0.0], exclude_subject="self")

        subject_ids = {m.subject_id for m in matches}
        self.assertNotIn("self", subject_ids)
        self.assertIn("other", subject_ids)

    def test_top_k_limits_results(self):
        for i in range(5):
            self._make_template(f"s{i}", [1.0, float(i) * 0.01])
        matches = identify("face", vector=[1.0, 0.0], top_k=2)
        self.assertEqual(len(matches), 2)

    def test_pgvector_flag_routes_without_importing_pgvector(self):
        BiometricConfig.vector_index = "pgvector"
        import biometric.services as services_module

        called = {}

        def fake_pgvector_path(provider, modality, probe_vector, top_k, scope, exclude_subject):
            called["hit"] = True
            return []

        original = services_module._identify_pgvector
        services_module._identify_pgvector = fake_pgvector_path
        try:
            result = identify("face", vector=[1.0, 0.0])
        finally:
            services_module._identify_pgvector = original

        self.assertTrue(called.get("hit"))
        self.assertEqual(result, [])

    def test_pgvector_without_app_installed_raises_improperly_configured(self):
        # §6.2: the biometric_pgvector app is the gate, not the pgvector
        # package — ImproperlyConfigured is raised before any import attempt.
        # apps.is_installed is mocked rather than relied on ambiently, so this
        # holds both where biometric_pgvector is absent and where it is
        # actually installed (the pgvector test run — see biometric_pgvector's
        # own tests for the "installed" behaviour).
        from django.apps import apps as django_apps
        from django.core.exceptions import ImproperlyConfigured

        BiometricConfig.vector_index = "pgvector"
        with patch.object(django_apps, "is_installed", return_value=False):
            with self.assertRaises(ImproperlyConfigured):
                identify("face", vector=[1.0, 0.0])


class TestFuse(SimpleTestCase):

    def setUp(self):
        self._modalities = BiometricConfig.modalities
        self._risk_profiles = BiometricConfig.risk_profiles
        self._fusion = BiometricConfig.fusion
        BiometricConfig.modalities = {
            "face": {"threshold": 0.7},
            "fingerprint": {"threshold": 50.0},
        }

    def tearDown(self):
        BiometricConfig.modalities = self._modalities
        BiometricConfig.risk_profiles = self._risk_profiles
        BiometricConfig.fusion = self._fusion

    def test_weighted_mean_normalised_to_threshold(self):
        # Both legs exactly at their threshold -> normalised score == 1.0 -> accept.
        decision = fuse(
            {"face": 0.7, "fingerprint": 50.0},
            weights={"face": 1.0, "fingerprint": 1.0},
            thresholds={"accept": 1.0, "review": 0.8},
        )
        self.assertEqual(decision.outcome, "accept")
        self.assertAlmostEqual(decision.score, 1.0, places=5)

    def test_bands_accept_review_reject(self):
        thresholds = {"accept": 1.0, "review": 0.8}
        accept = fuse({"face": 0.7}, weights={"face": 1.0}, thresholds=thresholds)
        review = fuse({"face": 0.6}, weights={"face": 1.0}, thresholds=thresholds)  # 0.6/0.7 ≈ 0.857
        reject = fuse({"face": 0.3}, weights={"face": 1.0}, thresholds=thresholds)  # 0.3/0.7 ≈ 0.43

        self.assertEqual(accept.outcome, "accept")
        self.assertEqual(review.outcome, "review")
        self.assertEqual(reject.outcome, "reject")

    def test_required_leg_missing_caps_at_review(self):
        # Face alone would accept, but fingerprint is required and absent.
        decision = fuse(
            {"face": 0.7, "fingerprint": None},
            weights={"face": 1.0},
            thresholds={"accept": 1.0, "review": 0.5},
            required=frozenset({"fingerprint"}),
        )
        self.assertEqual(decision.outcome, "review")
        self.assertTrue(any("fingerprint" in r for r in decision.reasons))

    def test_floor_breach_forces_floor_decision(self):
        decision = fuse(
            {"face": 0.7, "fingerprint": 5.0},
            weights={"face": 1.0, "fingerprint": 1.0},
            thresholds={"accept": 1.0, "review": 0.5},
            floors={"fingerprint": 20.0},
            floor_decision="reject",
        )
        self.assertEqual(decision.outcome, "reject")

    def test_tighten_only_takes_the_stricter_of_multiple_forced_outcomes(self):
        # required-missing forces >= review; floor breach forces floor_decision=reject.
        # The combined outcome must be reject (the stricter one), never review.
        decision = fuse(
            {"face": 0.7, "voice": None, "fingerprint": 1.0},
            weights={"face": 1.0},
            thresholds={"accept": 1.0, "review": 0.5},
            floors={"fingerprint": 10.0},
            floor_decision="reject",
            required=frozenset({"voice"}),
        )
        self.assertEqual(decision.outcome, "reject")

    def test_no_scored_modality_rejects(self):
        decision = fuse({"face": None}, weights={"face": 1.0})
        self.assertEqual(decision.outcome, "reject")
        self.assertIsNone(decision.score)

    def test_zero_or_negative_weight_leg_ignored(self):
        decision = fuse(
            {"face": 0.0, "fingerprint": 50.0},
            weights={"face": 0.0, "fingerprint": 1.0},
            thresholds={"accept": 1.0, "review": 0.5},
        )
        self.assertAlmostEqual(decision.score, 1.0, places=5)


class TestFuseRiskProfile(SimpleTestCase):
    """fuse(risk_profile=...) — §6.8."""

    PROFILES = {
        "strict_accept": {"thresholds": {"accept": 1.2}},
        "floor_reject": {"floors": {"fingerprint": 40.0}, "floor_decision": "reject"},
        "needs_fingerprint": {"required": ["fingerprint"]},
        "face_08": {"modality_thresholds": {"face": 0.8}},
    }

    def setUp(self):
        self._snapshot = {
            "modalities": BiometricConfig.modalities,
            "fusion": BiometricConfig.fusion,
            "risk_profiles": BiometricConfig.risk_profiles,
        }
        BiometricConfig.modalities = {
            "face": {"threshold": 0.7},
            "fingerprint": {"threshold": 50.0},
        }
        BiometricConfig.fusion = {
            "weights": {"face": 1.0, "fingerprint": 1.0},
            "thresholds": {"accept": 1.0, "review": 0.8},
            "floors": {},
            "floor_decision": "review",
        }
        BiometricConfig.risk_profiles = dict(self.PROFILES)

    def tearDown(self):
        for key, value in self._snapshot.items():
            setattr(BiometricConfig, key, value)

    def test_default_unchanged_none_empty_and_omitted_identical(self):
        faces = [None, -0.2] + [i / 10 for i in range(11)]
        fingerprints = [None] + [float(v) for v in range(0, 101, 10)]
        for face in faces:
            for fingerprint in fingerprints:
                for required in (frozenset(), frozenset({"fingerprint"})):
                    scores = {"face": face, "fingerprint": fingerprint}
                    omitted = fuse(scores, required=required)
                    self.assertEqual(omitted, fuse(scores, required=required, risk_profile=None))
                    self.assertEqual(omitted, fuse(scores, required=required, risk_profile=""))
                    self.assertEqual(omitted.risk_profile, "")

    def test_raised_accept_turns_base_accept_into_review(self):
        scores = {"face": 0.7, "fingerprint": 50.0}
        self.assertEqual(fuse(scores).outcome, "accept")
        self.assertEqual(fuse(scores, risk_profile="strict_accept").outcome, "review")

    def test_profile_floor_with_reject_rejects(self):
        scores = {"face": 0.7, "fingerprint": 35.0}   # (1.0 + 0.7) / 2 = 0.85 -> review
        self.assertEqual(fuse(scores).outcome, "review")
        decision = fuse(scores, risk_profile="floor_reject")
        self.assertEqual(decision.outcome, "reject")
        self.assertTrue(any("floor 40.0" in reason for reason in decision.reasons))

    def test_profile_required_missing_leg_caps_at_review(self):
        scores = {"face": 0.7, "fingerprint": None}
        self.assertEqual(fuse(scores).outcome, "accept")
        decision = fuse(scores, risk_profile="needs_fingerprint")
        self.assertEqual(decision.outcome, "review")
        self.assertTrue(any("fingerprint" in reason for reason in decision.reasons))

    def test_modality_threshold_lowers_normalised_score(self):
        BiometricConfig.fusion = {**BiometricConfig.fusion, "weights": {"face": 1.0}}
        self.assertAlmostEqual(fuse({"face": 0.7}).score, 1.0, places=9)
        decision = fuse({"face": 0.7}, risk_profile="face_08")
        self.assertAlmostEqual(decision.score, 0.875, places=9)
        self.assertEqual(decision.outcome, "review")

    def test_raised_modality_threshold_never_lifts_a_negative_leg(self):
        scores = {"face": -0.5, "fingerprint": 100.0}
        base = fuse(scores)
        profiled = fuse(scores, risk_profile="face_08")
        self.assertAlmostEqual(profiled.score, base.score, places=9)

    def test_decision_carries_profile_name(self):
        decision = fuse({"face": 0.7, "fingerprint": 50.0}, risk_profile="needs_fingerprint")
        self.assertEqual(decision.risk_profile, "needs_fingerprint")

    def test_unknown_profile_raises_before_scoring(self):
        with self.assertRaises(UnknownRiskProfileError):
            fuse({}, risk_profile="nope")


class TestVerifyRiskProfile(_MultimodalServiceTestCase):
    """verify(risk_profile=...) — §6.8."""

    def setUp(self):
        super().setUp()
        BiometricConfig.risk_profiles = {
            "voice_strict": {"modality_thresholds": {"voice_device": 70}},
            "fingerprint_floor": {"floors": {"fingerprint": 60.0}},
        }

    def test_profile_raises_threshold_and_is_recorded(self):
        base_result = verify(SUBJECT_MODEL, "s1", "voice_device", device_score=60.0, actor="tester")
        base_row = BiometricVerification.objects.get(subject_id="s1", risk_profile="")

        self.assertTrue(base_result.verified)
        self.assertEqual(base_row.threshold, 48)
        self.assertEqual(base_result.risk_profile, "")

        result = verify(
            SUBJECT_MODEL, "s1", "voice_device", device_score=60.0, actor="tester", risk_profile="voice_strict",
        )
        row = BiometricVerification.objects.get(subject_id="s1", risk_profile="voice_strict")

        self.assertFalse(result.verified)
        self.assertFalse(row.verified)
        self.assertEqual(row.threshold, 70)
        self.assertEqual(result.threshold, 70)
        self.assertEqual(result.risk_profile, "voice_strict")

    def test_server_path_uses_profile_threshold(self):
        provider = FakeEmbeddingProvider()
        reference = provider.extract(b"reference-photo").vector
        base_threshold = BiometricConfig.modalities["face"]["threshold"]
        probe, similarity = next(
            (candidate, provider.similarity(provider.extract(candidate).vector, reference))
            for candidate in (f"probe-{i}".encode() for i in range(1000))
            if base_threshold + 0.01 < provider.similarity(provider.extract(candidate).vector, reference) < 0.99
        )
        profile_threshold = (similarity + 1.0) / 2
        BiometricConfig.risk_profiles = {"face_strict": {"modality_thresholds": {"face": profile_threshold}}}
        enrol(SUBJECT_MODEL, "s1", "face", b"reference-photo", actor="tester")

        base_result = verify(SUBJECT_MODEL, "s1", "face", sample=probe, actor="tester")
        result = verify(SUBJECT_MODEL, "s1", "face", sample=probe, actor="tester", risk_profile="face_strict")

        self.assertTrue(base_result.verified)
        self.assertAlmostEqual(base_result.confidence, similarity, places=9)
        self.assertFalse(result.verified)
        self.assertAlmostEqual(result.confidence, similarity, places=9)
        row = BiometricVerification.objects.get(subject_id="s1", risk_profile="face_strict")
        self.assertAlmostEqual(row.threshold, profile_threshold, places=9)

    def test_profile_not_touching_modality_keeps_threshold_but_records_name(self):
        result = verify(
            SUBJECT_MODEL, "s1", "voice_device", device_score=60.0, actor="tester",
            risk_profile="fingerprint_floor",
        )
        row = BiometricVerification.objects.get(subject_id="s1")

        self.assertTrue(result.verified)
        self.assertEqual(row.threshold, 48)
        self.assertEqual(row.risk_profile, "fingerprint_floor")

    def test_unknown_profile_raises_writes_no_row_and_never_extracts(self):
        with patch.object(FakeEmbeddingProvider, "extract") as extract:
            with self.assertRaises(UnknownRiskProfileError):
                verify(SUBJECT_MODEL, "s1", "face", sample=b"probe", actor="tester", risk_profile="nope")
            extract.assert_not_called()
        self.assertEqual(BiometricVerification.objects.count(), 0)

    def test_row_risk_profile_defaults_to_empty_string(self):
        verify(SUBJECT_MODEL, "s1", "voice_device", device_score=60.0, actor="tester")
        self.assertEqual(BiometricVerification.objects.get(subject_id="s1").risk_profile, "")


class TestConsolidate(_MultimodalServiceTestCase):

    def test_repoints_active_templates_to_kept(self):
        enrol(SUBJECT_MODEL, "retired-1", "face", b"photo", actor="tester")

        counts = consolidate(SUBJECT_MODEL, "kept-1", "retired-1", actor="tester")

        self.assertEqual(counts.get("face"), 1)
        self.assertFalse(
            BiometricTemplate.objects.filter(subject_id="retired-1", validity_to__isnull=True).exists()
        )
        self.assertTrue(
            BiometricTemplate.objects.filter(subject_id="kept-1", modality="face", validity_to__isnull=True).exists()
        )

    def test_supersedes_retired_row_on_collision(self):
        enrol(SUBJECT_MODEL, "kept-1", "face", b"kept-photo", actor="tester")
        enrol(SUBJECT_MODEL, "retired-1", "face", b"retired-photo", actor="tester")

        consolidate(SUBJECT_MODEL, "kept-1", "retired-1", actor="tester")

        # kept's original row stays active; retired's row is superseded, not moved.
        kept_active = BiometricTemplate.objects.filter(
            subject_id="kept-1", modality="face", validity_to__isnull=True,
        )
        self.assertEqual(kept_active.count(), 1)
        retired_row = BiometricTemplate.objects.get(subject_id="retired-1", modality="face")
        self.assertIsNotNone(retired_row.validity_to)

    def test_writes_access_log_entry(self):
        enrol(SUBJECT_MODEL, "retired-1", "face", b"photo", actor="tester")
        consolidate(SUBJECT_MODEL, "kept-1", "retired-1", actor="merge-actor")

        log = BiometricAccessLog.objects.get(subject_id="kept-1", purpose="consolidate")
        self.assertEqual(log.actor, "merge-actor")
        self.assertEqual(len(log.template_ids), 1)

    def test_noop_when_retired_has_no_templates(self):
        counts = consolidate(SUBJECT_MODEL, "kept-1", "retired-1", actor="tester")
        self.assertEqual(counts, {})
        self.assertFalse(BiometricAccessLog.objects.filter(subject_id="kept-1").exists())


class TestOnSubjectMergedSignalHandler(_MultimodalServiceTestCase):
    """signals.on_subject_merged bridges deduplication.subject_merged -> consolidate()."""

    def test_flat_kwargs_shape(self):
        enrol(SUBJECT_MODEL, "retired-1", "face", b"photo", actor="tester")

        on_subject_merged(
            sender=None, subject_model=SUBJECT_MODEL,
            kept_id="kept-1", retired_id="retired-1", actor="tester", policy="retire",
        )

        self.assertTrue(
            BiometricTemplate.objects.filter(subject_id="kept-1", validity_to__isnull=True).exists()
        )

    def test_register_service_signal_wrapper_shape(self):
        """Shape produced by core.signals.register_service_signal's AFTER call."""
        enrol(SUBJECT_MODEL, "retired-2", "face", b"photo", actor="tester")

        on_subject_merged(
            sender=None, cls_=None, data=[(), {}], context=None,
            result={
                "subject_model": SUBJECT_MODEL, "kept_id": "kept-2",
                "retired_id": "retired-2", "actor": "tester", "policy": "delete",
            },
        )

        self.assertTrue(
            BiometricTemplate.objects.filter(subject_id="kept-2", validity_to__isnull=True).exists()
        )

    def test_missing_payload_does_not_raise(self):
        on_subject_merged(sender=None, cls_=None, data=None, context=None, result=None)

    def test_bind_service_signals_registers_handler(self):
        from core.signals import REGISTERED_SERVICE_SIGNALS

        registered = REGISTERED_SERVICE_SIGNALS.get("deduplication.subject_merged")
        self.assertIsNotNone(registered)
        if registered.is_signal_registered():
            self.assertIn(on_subject_merged, registered.connected_signals["after"])

    def test_real_deduplication_merge_subjects_triggers_consolidate(self):
        """
        End-to-end through the real deduplication.services.merge_subjects
        (installed side-by-side in this environment): its
        @register_service_signal('deduplication.subject_merged') classmethod
        returns {"subject_model", "kept_id", "retired_id", "actor" (username
        string), "policy"}, delivered to AFTER receivers as kwargs["result"].
        Skips cleanly where deduplication isn't installed.
        """
        try:
            from core.models import User
            from deduplication.services import merge_subjects
            from individual.models import Individual
        except ImportError:
            self.skipTest("deduplication/individual not installed in this environment")

        actor = User.objects.first()
        if actor is None:
            # Bootstrap one: HistoryModel.save() accepts user=self on a brand new
            # (as yet unsaved) instance — the same pattern used to create the very
            # first user in a fresh openIMIS database.
            actor = User(username="dedup-merge-tester")
            actor.save(user=actor)

        from datetime import date

        kept = Individual(first_name="Kept", last_name="Subject", dob=date(1990, 1, 1))
        kept.save(user=actor)
        retired = Individual(first_name="Retired", last_name="Subject", dob=date(1990, 1, 1))
        retired.save(user=actor)

        enrol(SUBJECT_MODEL, str(retired.id), "face", b"photo", actor="tester")

        # merge_subjects emits via transaction.on_commit(), which TestCase's
        # rolled-back transaction never reaches — capture and fire it manually.
        with self.captureOnCommitCallbacks(execute=True):
            merge_subjects(kept, retired, actor, policy="delete")

        self.assertTrue(
            BiometricTemplate.objects.filter(
                subject_model=SUBJECT_MODEL, subject_id=str(kept.id), validity_to__isnull=True,
            ).exists()
        )


class TestPurge(_MultimodalServiceTestCase):

    def test_noop_without_policy_row(self):
        self.assertIsNone(purge())

    def test_noop_when_disabled(self):
        BiometricRetentionPolicy.objects.create(purge_enabled=False, template_retention_days=30)
        self.assertIsNone(purge())

    def test_check_constraint_blocks_enabled_without_days(self):
        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                BiometricRetentionPolicy.objects.create(purge_enabled=True, template_retention_days=None)

    def test_purges_stale_templates_and_writes_tombstone(self):
        BiometricRetentionPolicy.objects.create(purge_enabled=True, template_retention_days=30)
        now = timezone.now()

        stale = enrol(SUBJECT_MODEL, "s1", "face", b"old-photo", actor="tester")
        BiometricTemplate.objects.filter(id=stale.id).update(validity_to=now - timedelta(days=40))

        tombstone = purge(now=now, actor="retention")

        self.assertIsNotNone(tombstone)
        self.assertIsInstance(tombstone, BiometricErasure)
        self.assertEqual(tombstone.subject_id, "s1")
        self.assertEqual(tombstone.erased.get("face"), 1)
        self.assertFalse(BiometricTemplate.objects.filter(id=stale.id).exists())

    def test_leaves_active_and_recently_superseded_templates(self):
        BiometricRetentionPolicy.objects.create(purge_enabled=True, template_retention_days=30)
        now = timezone.now()

        active = enrol(SUBJECT_MODEL, "s1", "face", b"current-photo", actor="tester")
        recent = enrol(SUBJECT_MODEL, "s2", "face", b"recent-old-photo", actor="tester")
        BiometricTemplate.objects.filter(id=recent.id).update(validity_to=now - timedelta(days=5))

        result = purge(now=now, actor="retention")

        self.assertIsNone(result)
        self.assertTrue(BiometricTemplate.objects.filter(id=active.id).exists())
        self.assertTrue(BiometricTemplate.objects.filter(id=recent.id).exists())

    # --- active-template retention (§6.3) ---

    def test_active_purge_disabled_by_default_leaves_old_active_template(self):
        BiometricRetentionPolicy.objects.create(
            purge_enabled=False, purge_active_enabled=False,
        )
        now = timezone.now()
        old_active = enrol(SUBJECT_MODEL, "s1", "face", b"old-active-photo", actor="tester")
        BiometricTemplate.objects.filter(id=old_active.id).update(
            validity_from=now - timedelta(days=400)
        )

        result = purge(now=now, actor="retention")

        self.assertIsNone(result)
        self.assertTrue(BiometricTemplate.objects.filter(id=old_active.id).exists())

    def test_active_purge_check_constraint_blocks_enabled_without_days(self):
        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                BiometricRetentionPolicy.objects.create(
                    purge_active_enabled=True, active_template_retention_days=None,
                )

    def test_active_purge_erases_old_active_template_with_active_age_reason(self):
        BiometricRetentionPolicy.objects.create(
            purge_active_enabled=True, active_template_retention_days=365,
        )
        now = timezone.now()
        old_active = enrol(SUBJECT_MODEL, "s1", "face", b"old-active-photo", actor="tester")
        BiometricTemplate.objects.filter(id=old_active.id).update(
            validity_from=now - timedelta(days=400)
        )

        tombstone = purge(now=now, actor="retention")

        self.assertIsNotNone(tombstone)
        self.assertEqual(tombstone.reason, "ACTIVE_AGE")
        self.assertFalse(BiometricTemplate.objects.filter(id=old_active.id).exists())

    def test_active_purge_leaves_recent_active_template(self):
        BiometricRetentionPolicy.objects.create(
            purge_active_enabled=True, active_template_retention_days=365,
        )
        recent_active = enrol(SUBJECT_MODEL, "s1", "face", b"recent-active-photo", actor="tester")

        result = purge(actor="retention")

        self.assertIsNone(result)
        self.assertTrue(BiometricTemplate.objects.filter(id=recent_active.id).exists())

    def test_superseded_purged_before_active(self):
        # Both windows enabled: a superseded row and an old-but-active row are
        # each erased by their own pass, with distinct tombstone reasons.
        BiometricRetentionPolicy.objects.create(
            purge_enabled=True, template_retention_days=30,
            purge_active_enabled=True, active_template_retention_days=365,
        )
        now = timezone.now()

        superseded = enrol(SUBJECT_MODEL, "s1", "face", b"superseded-photo", actor="tester")
        BiometricTemplate.objects.filter(id=superseded.id).update(
            validity_to=now - timedelta(days=40),
        )
        old_active = enrol(SUBJECT_MODEL, "s2", "face", b"old-active-photo", actor="tester")
        BiometricTemplate.objects.filter(id=old_active.id).update(
            validity_from=now - timedelta(days=400),
        )

        purge(now=now, actor="retention")

        self.assertFalse(BiometricTemplate.objects.filter(id=superseded.id).exists())
        self.assertFalse(BiometricTemplate.objects.filter(id=old_active.id).exists())
        reasons = set(
            BiometricErasure.objects.filter(subject_id__in=["s1", "s2"]).values_list("reason", flat=True)
        )
        self.assertEqual(reasons, {"retention", "ACTIVE_AGE"})


class TestEraseSubject(_MultimodalServiceTestCase):
    """erase_subject() removes every template of one subject, superseded ones included."""

    def _held(self, subject_id, subject_model=SUBJECT_MODEL):
        return BiometricTemplate.objects.filter(subject_model=subject_model, subject_id=subject_id).count()

    def _enrol_history(self, subject_id):
        for modality, sample in (("face", b"photo-1"), ("face", b"photo-2"), ("fingerprint", b"print")):
            enrol(SUBJECT_MODEL, subject_id, modality, sample, actor="agent")

    def test_erases_active_and_superseded_templates_of_every_modality(self):
        self._enrol_history("s1")
        self._enrol_history("s2")
        self.assertEqual(self._held("s1"), 3)

        tombstone = erase_subject(SUBJECT_MODEL, "s1", reason="consent_withdrawn", actor="officer-1")

        self.assertEqual((self._held("s1"), self._held("s2")), (0, 3))
        self.assertEqual(
            (tombstone.subject_model, tombstone.subject_id, tombstone.reason, tombstone.erased_by, tombstone.erased),
            (SUBJECT_MODEL, "s1", "consent_withdrawn", "officer-1", {"face": 2, "fingerprint": 1}),
        )
        self.assertEqual(sorted(tombstone.modalities), ["face", "fingerprint"])
        self.assertIsNotNone(tombstone.erased_at)

    def test_erasing_again_removes_nothing_and_writes_no_tombstone(self):
        self._enrol_history("s1")
        erase_subject(SUBJECT_MODEL, "s1", reason="consent_withdrawn", actor="officer-1")

        self.assertIsNone(erase_subject(SUBJECT_MODEL, "s1", reason="consent_withdrawn", actor="officer-1"))
        self.assertEqual(BiometricErasure.objects.filter(subject_id="s1").count(), 1)

    def test_a_subject_of_another_model_with_the_same_id_keeps_its_templates(self):
        self._enrol_history("s1")
        enrol("other.Model", "s1", "face", b"photo", actor="agent")

        erase_subject(SUBJECT_MODEL, "s1", reason="consent_withdrawn", actor="officer-1")

        self.assertEqual(self._held("s1", "other.Model"), 1)

    def test_the_subject_model_defaults_to_the_configured_one(self):
        self._enrol_history("s1")
        with patch.object(BiometricConfig, "subject_model", SUBJECT_MODEL):
            self.assertIsNotNone(erase_subject(subject_id="s1", reason="consent_withdrawn", actor="officer-1"))
        self.assertEqual(self._held("s1"), 0)

    def test_the_templates_stay_when_the_tombstone_is_not_written(self):
        self._enrol_history("s1")
        with patch.object(BiometricErasure.objects, "create", side_effect=IntegrityError("refused")):
            with self.assertRaises(IntegrityError):
                erase_subject(SUBJECT_MODEL, "s1", reason="consent_withdrawn", actor="officer-1")
        self.assertEqual(self._held("s1"), 3)

    def test_needs_a_subject_a_reason_and_an_actor(self):
        self._enrol_history("s1")
        for subject_id, reason, actor in ((None, "r", "a"), ("", "r", "a"), ("s1", "", "a"), ("s1", "r", "")):
            with self.subTest(subject_id=subject_id, reason=reason, actor=actor):
                with self.assertRaises(TypeError):
                    erase_subject(SUBJECT_MODEL, subject_id, reason=reason, actor=actor)
        self.assertEqual(self._held("s1"), 3)


class TestTemplatesOf(_MultimodalServiceTestCase):

    def test_decrypts_and_logs_access(self):
        key = Fernet.generate_key()
        BiometricConfig.template_key = key

        plaintext_provider = FakeEmbeddingProvider()
        expected_vector = plaintext_provider.extract(b"photo").vector
        template = enrol(SUBJECT_MODEL, "s1", "face", b"photo", actor="tester")

        results = templates_of(SUBJECT_MODEL, "s1", actor="reader", purpose="review")

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["vector"], expected_vector)

        log = BiometricAccessLog.objects.get(subject_id="s1", purpose="review")
        self.assertEqual(log.actor, "reader")
        self.assertEqual(log.template_ids, [str(template.id)])

    def test_filters_by_modality(self):
        enrol(SUBJECT_MODEL, "s1", "face", b"photo", actor="tester")
        enrol(SUBJECT_MODEL, "s1", "fingerprint", b"print", actor="tester")

        results = templates_of(SUBJECT_MODEL, "s1", modality="face", actor="reader")

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["modality"], "face")


class TestSubjectModelDefault(_MultimodalServiceTestCase):
    """subject_model is optional everywhere, defaulting to BIOMETRIC["SUBJECT_MODEL"] (§6.3)."""

    def setUp(self):
        super().setUp()
        self._subject_model_default = BiometricConfig.subject_model
        BiometricConfig.subject_model = "individual.Individual"

    def tearDown(self):
        BiometricConfig.subject_model = self._subject_model_default
        super().tearDown()

    def test_enrol_defaults_subject_model(self):
        template = enrol(subject_id="s1", modality="face", sample=b"photo", actor="tester")
        self.assertEqual(template.subject_model, "individual.Individual")

    def test_verify_defaults_subject_model(self):
        enrol(subject_id="s1", modality="face", sample=b"reference-photo", actor="tester")
        result = verify(subject_id="s1", modality="face", sample=b"reference-photo", actor="tester")
        self.assertTrue(result.verified)
        self.assertTrue(
            BiometricVerification.objects.filter(
                subject_model="individual.Individual", subject_id="s1",
            ).exists()
        )

    def test_consolidate_defaults_subject_model(self):
        enrol(subject_id="retired-1", modality="face", sample=b"photo", actor="tester")
        counts = consolidate(kept_id="kept-1", retired_id="retired-1", actor="tester")
        self.assertEqual(counts.get("face"), 1)
        self.assertTrue(
            BiometricTemplate.objects.filter(
                subject_model="individual.Individual", subject_id="kept-1", validity_to__isnull=True,
            ).exists()
        )

    def test_templates_of_defaults_subject_model(self):
        enrol(subject_id="s1", modality="face", sample=b"photo", actor="tester")
        results = templates_of(subject_id="s1", actor="reader")
        self.assertEqual(len(results), 1)

    def test_explicit_subject_model_still_wins_over_default(self):
        BiometricConfig.subject_model = "individual.Individual"
        template = enrol(
            subject_model="other.Model", subject_id="s1", modality="face",
            sample=b"photo", actor="tester",
        )
        self.assertEqual(template.subject_model, "other.Model")


def _png(array) -> bytes:
    import numpy as np
    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(np.asarray(array, dtype=np.uint8)).save(buffer, format="PNG")
    return buffer.getvalue()


def _sharp_png(seed=7) -> bytes:
    import numpy as np

    return _png(np.random.default_rng(seed).integers(0, 256, size=(64, 64), dtype=np.uint8))


def _blurry_png(level=128) -> bytes:
    import numpy as np

    return _png(np.full((64, 64), level, dtype=np.uint8))


def _keys_and_leaves(node, keys=None, leaves=None):
    """Every dict key and every leaf value of a JSON document, as (set, list)."""
    keys = set() if keys is None else keys
    leaves = [] if leaves is None else leaves
    if isinstance(node, dict):
        for key, value in node.items():
            keys.add(key)
            _keys_and_leaves(value, keys, leaves)
    elif isinstance(node, list):
        for value in node:
            _keys_and_leaves(value, keys, leaves)
    else:
        leaves.append(node)
    return keys, leaves


@skipUnless(pillow_available(), "Pillow is not importable")
class TestEnrolQualityGate(_MultimodalServiceTestCase):

    def _enforce(self, **modalities):
        BiometricConfig.quality = {"mode": "enforce", "modalities": modalities}

    def test_advisory_default_leaves_enrol_unchanged_and_stores_verdict(self):
        BiometricConfig.dedup_threshold = {"face": 0.9}
        sample = _blurry_png()
        previous = enrol(SUBJECT_MODEL, "s1", "face", b"earlier-photo", actor="tester")

        row = enrol(SUBJECT_MODEL, "s1", "face", sample, actor="tester", metadata={"cuvee_id": 3})

        self.assertEqual(row.vector, _hash_to_vector(sample, 8))
        self.assertIsNone(row.quality)
        self.assertEqual(row.metadata, {"cuvee_id": 3, "consent_checks": []})
        previous.refresh_from_db()
        self.assertIsNotNone(previous.validity_to)
        self.assertIsNone(row.validity_to)

        row.refresh_from_db()
        self.assertEqual(row.quality_verdict["status"], "REFUSED")
        self.assertEqual(row.quality_verdict["mode"], "advisory")
        self.assertEqual(row.quality_verdict["reasons"], ["sharpness_below_min"])

        self.assertIn(str(row.id), [m.template_id for m in identify("face", sample=sample)])
        enrol(SUBJECT_MODEL, "s2", "face", sample, actor="tester")
        pairs = [{c.subject_a, c.subject_b} for c in BiometricCandidateSource(modality="face").scan(None)]
        self.assertIn({"s1", "s2"}, pairs)

    def test_enforce_refuses_blurry_sample_and_keeps_previous_template(self):
        self._enforce()
        previous = enrol(SUBJECT_MODEL, "s1", "face", _sharp_png(), actor="tester")
        count = BiometricTemplate.objects.count()

        with self.assertRaises(QualityRefusedError) as ctx:
            enrol(SUBJECT_MODEL, "s1", "face", _blurry_png(), actor="tester")

        self.assertEqual(ctx.exception.verdict.reasons, ["sharpness_below_min"])
        self.assertNotIn("s1", str(ctx.exception))
        previous.refresh_from_db()
        self.assertIsNone(previous.validity_to)
        self.assertEqual(BiometricTemplate.objects.count(), count)

    def test_enforce_accepts_sharp_sample(self):
        self._enforce()
        row = enrol(SUBJECT_MODEL, "s1", "face", _sharp_png(), actor="tester")
        self.assertEqual(row.quality_verdict["status"], "ACCEPTED")
        self.assertEqual(row.quality_verdict["mode"], "enforce")

    def test_enforce_refuses_provider_roll_beyond_bound(self):
        self._enforce()
        ProviderRegistry.get_provider("face").face_geometry = FaceGeometry(pose={"roll": 30.0})
        with self.assertRaises(QualityRefusedError) as ctx:
            enrol(SUBJECT_MODEL, "s1", "face", _sharp_png(), actor="tester")
        self.assertEqual(ctx.exception.verdict.reasons, ["roll_above_max"])
        self.assertFalse(BiometricTemplate.objects.filter(subject_id="s1").exists())

    def test_enforce_enrols_fingerprint_not_assessed(self):
        self._enforce()
        row = enrol(SUBJECT_MODEL, "s1", "fingerprint", b"tmpl", actor="tester")
        self.assertEqual(row.quality_verdict["status"], "NOT_ASSESSED")
        self.assertEqual(row.template, b"tmpl")

    def test_enforce_refuses_fingerprint_below_configured_min_quality(self):
        self._enforce(fingerprint={"min_quality": 40})
        ProviderRegistry.get_provider("fingerprint").reported_quality = 10.0
        with self.assertRaises(QualityRefusedError) as ctx:
            enrol(SUBJECT_MODEL, "s1", "fingerprint", b"tmpl", actor="tester")
        self.assertEqual(ctx.exception.verdict.reasons, ["provider_quality_below_min"])

    def test_device_template_on_non_image_sample_is_not_assessed(self):
        self._enforce()
        device = Extracted(vector=[0.1] * 8, quality=None)
        row = enrol(SUBJECT_MODEL, "s1", "face", b"raw", actor="tester", device_template=device)
        self.assertEqual(row.quality_verdict["status"], "NOT_ASSESSED")
        sharp = next(m for m in row.quality_verdict["measures"] if m["name"] == "sharpness")
        self.assertEqual(sharp["detail"], "sample_not_image")

    def test_device_template_geometry_is_judged(self):
        self._enforce()
        device = Extracted(vector=[0.1] * 8, face=FaceGeometry(pose={"roll": 30.0}))
        with self.assertRaises(QualityRefusedError) as ctx:
            enrol(SUBJECT_MODEL, "s1", "face", b"raw", actor="tester", device_template=device)
        self.assertEqual(ctx.exception.verdict.reasons, ["roll_above_max"])

    def test_geometry_is_never_persisted(self):
        box = (3.25, 4.75, 57.125, 58.625)
        landmarks = {
            "left_eye": (21.375, 23.625), "right_eye": (41.875, 24.125), "nose": (31.625, 37.25),
            "mouth_left": (24.375, 47.875), "mouth_right": (39.625, 48.125),
        }
        ProviderRegistry.get_provider("face").face_geometry = FaceGeometry(box=box, landmarks=landmarks)

        row = enrol(SUBJECT_MODEL, "s1", "face", _sharp_png(), actor="tester", metadata={"k": "v"})
        row.refresh_from_db()

        self.assertEqual(row.metadata, {"k": "v", "consent_checks": []})
        coordinates = {c for point in landmarks.values() for c in point} | set(box)
        keys, leaves = _keys_and_leaves(row.quality_verdict)
        self.assertFalse({"box", "landmarks", "face", "pose"} & keys)
        self.assertFalse([v for v in leaves if isinstance(v, float) and v in coordinates])

    def test_quality_status_property(self):
        row = enrol(SUBJECT_MODEL, "s1", "face", _sharp_png(), actor="tester")
        self.assertEqual(row.quality_status, "ACCEPTED")
        legacy = BiometricTemplate.objects.create(
            subject_model=SUBJECT_MODEL, subject_id="s2", modality="face", kind="embedding",
            vector=[1.0], provider="fake_embedding", model_name="",
        )
        legacy.refresh_from_db()
        self.assertIsNone(legacy.quality_verdict)
        self.assertIsNone(legacy.quality_status)

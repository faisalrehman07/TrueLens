"""API tests: health, scan flow, validation, report, feedback."""

import io
import random

from PIL import Image


def make_png_bytes(size=(320, 240), noisy=True) -> bytes:
    image = Image.new("RGB", size)
    if noisy:
        rng = random.Random(42)
        pixels = [
            (rng.randint(0, 255), rng.randint(0, 255), rng.randint(0, 255))
            for _ in range(size[0] * size[1])
        ]
        image.putdata(pixels)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def upload(client, data: bytes, filename="photo.png", content_type="image/png"):
    return client.post(
        "/v1/scans", files={"file": (filename, data, content_type)}
    )


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["queue_mode"] == "inline"
    # The ML classifier is a stub in the skeleton: it must say so honestly.
    assert body["ml_classifier_configured"] is False


def test_upload_image_scan_flow(client):
    response = upload(client, make_png_bytes())
    assert response.status_code == 201, response.text
    body = response.json()

    assert body["status"] == "completed"
    assert body["verdict"] in {"likely_ai", "inconclusive", "likely_real"}
    assert 0.0 <= body["ai_probability"] <= 1.0
    assert body["media_asset"]["media_kind"] == "image"
    assert body["media_asset"]["width"] == 320
    assert body["media_asset"]["height"] == 240
    assert len(body["media_asset"]["sha256"]) == 64

    evidence_names = {item["name"] for item in body["evidence"]}
    assert "content_credentials" in evidence_names
    assert "exif_camera" in evidence_names
    assert "pixel_noise" in evidence_names

    # ML stub must not fake a score.
    ml = next(item for item in body["evidence"] if item["name"] == "ml_classifier")
    assert ml["score"] is None
    assert ml["weight"] == 0.0


def test_ai_markers_push_verdict_to_likely_ai(client):
    data = make_png_bytes(size=(1024, 1024), noisy=False)
    data += b"\nC2PA trainedAlgorithmicMedia generated with Midjourney\n"
    response = upload(client, data, filename="render.png")
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["verdict"] == "likely_ai"
    assert body["ai_probability"] >= 0.75


def test_invalid_file_rejected(client):
    response = upload(
        client, b"this is not an image", filename="notes.txt",
        content_type="text/plain",
    )
    assert response.status_code == 415


def test_renamed_file_rejected_by_magic_bytes(client):
    # A text file renamed to .png must still be rejected.
    response = upload(client, b"plain text pretending to be a png")
    assert response.status_code == 415


def test_scan_detail_history_report_and_feedback(client):
    created = upload(client, make_png_bytes()).json()
    scan_id = created["id"]

    detail = client.get(f"/v1/scans/{scan_id}")
    assert detail.status_code == 200
    assert detail.json()["id"] == scan_id

    history = client.get("/v1/scans")
    assert history.status_code == 200
    assert history.json()["total"] >= 1
    assert any(item["id"] == scan_id for item in history.json()["items"])

    report = client.get(f"/v1/scans/{scan_id}/report")
    assert report.status_code == 200
    report_body = report.json()
    assert report_body["scan_id"] == scan_id
    assert report_body["evidence"]
    assert "not proof" in report_body["disclaimer"]

    feedback = client.post(
        f"/v1/scans/{scan_id}/feedback",
        json={"is_correct": False, "comment": "This was my own photo."},
    )
    assert feedback.status_code == 201
    assert feedback.json()["is_correct"] is False


def test_unknown_scan_returns_404(client):
    assert client.get("/v1/scans/does-not-exist").status_code == 404
    assert client.get("/v1/scans/does-not-exist/report").status_code == 404

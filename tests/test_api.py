from datetime import UTC, datetime, timedelta

T0 = datetime(2026, 1, 1, 10, 0, 0, tzinfo=UTC)


def sample(seconds: float, **fields) -> dict:
    base = {"face_detected": True, "eyes_visible": True, "head_offset": 0.0}
    return {"ts": (T0 + timedelta(seconds=seconds)).isoformat(), **base, **fields}


def new_session(client, name="Physics revision") -> str:
    resp = client.post("/api/sessions", json={"name": name, "student": "s-01"})
    assert resp.status_code == 201
    return resp.json()["id"]


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_dashboard_served(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert "EduSense" in resp.text


def test_create_and_get_session(client):
    sid = new_session(client)
    body = client.get(f"/api/sessions/{sid}").json()
    assert body["name"] == "Physics revision"
    assert body["sample_count"] == 0
    assert body["ended_at"] is None


def test_list_sessions_includes_sample_counts(client):
    a = new_session(client, "A")
    new_session(client, "B")
    client.post(f"/api/sessions/{a}/samples", json={"samples": [sample(0), sample(1)]})
    counts = {s["name"]: s["sample_count"] for s in client.get("/api/sessions").json()}
    assert counts == {"A": 2, "B": 0}


def test_ingest_scores_samples_server_side(client):
    sid = new_session(client)
    resp = client.post(
        f"/api/sessions/{sid}/samples",
        json={
            "samples": [
                sample(0),  # 1.0, attentive
                sample(1, eyes_visible=False),  # 0.7, attentive
                sample(2, face_detected=False, eyes_visible=False),  # 0.0
                sample(3, emotion="happiness", emotion_confidence=0.9),
            ]
        },
    )
    assert resp.status_code == 202
    assert resp.json() == {"accepted": 4}

    summary = client.get(f"/api/sessions/{sid}/summary").json()
    assert summary["sample_count"] == 4
    assert summary["avg_engagement"] == round((1.0 + 0.7 + 0.0 + 1.0) / 4, 4)
    assert summary["attention_rate"] == 0.75
    assert summary["face_presence_rate"] == 0.75
    assert summary["duration_seconds"] == 3.0
    assert summary["emotions"] == [{"emotion": "happiness", "count": 1, "share": 1.0}]


def test_timeline_buckets(client):
    sid = new_session(client)
    samples = [sample(s) for s in (0, 2, 4)] + [
        sample(s, face_detected=False, eyes_visible=False) for s in (10, 12)
    ]
    client.post(f"/api/sessions/{sid}/samples", json={"samples": samples})

    points = client.get(f"/api/sessions/{sid}/timeline?bucket_seconds=10").json()
    assert [(p["samples"], p["avg_engagement"], p["attention_rate"]) for p in points] == [
        (3, 1.0, 1.0),
        (2, 0.0, 0.0),
    ]


def test_empty_session_summary(client):
    sid = new_session(client)
    summary = client.get(f"/api/sessions/{sid}/summary").json()
    assert summary["sample_count"] == 0
    assert summary["avg_engagement"] is None
    assert client.get(f"/api/sessions/{sid}/timeline").json() == []


def test_unknown_session_404(client):
    assert client.get("/api/sessions/nope").status_code == 404
    assert client.get("/api/sessions/nope/summary").status_code == 404
    resp = client.post("/api/sessions/nope/samples", json={"samples": [sample(0)]})
    assert resp.status_code == 404


def test_invalid_samples_rejected(client):
    sid = new_session(client)
    url = f"/api/sessions/{sid}/samples"
    assert client.post(url, json={"samples": []}).status_code == 422
    assert client.post(url, json={"samples": [sample(0, head_offset=2)]}).status_code == 422
    assert client.post(url, json={"samples": [sample(0, emotion="bored")]}).status_code == 422


def test_batch_size_limit(make_client):
    client = make_client(max_batch_size=2)
    sid = new_session(client)
    resp = client.post(
        f"/api/sessions/{sid}/samples", json={"samples": [sample(i) for i in range(3)]}
    )
    assert resp.status_code == 413


def test_ended_session_rejects_samples(client):
    sid = new_session(client)
    ended = client.post(f"/api/sessions/{sid}/end").json()
    assert ended["ended_at"] is not None
    resp = client.post(f"/api/sessions/{sid}/samples", json={"samples": [sample(0)]})
    assert resp.status_code == 409


def test_api_key_required_for_writes_when_configured(make_client):
    client = make_client(api_key="secret")
    assert client.post("/api/sessions", json={"name": "x"}).status_code == 401
    resp = client.post("/api/sessions", json={"name": "x"}, headers={"X-API-Key": "secret"})
    assert resp.status_code == 201
    # Reads stay open so the dashboard works without a key.
    assert client.get("/api/sessions").status_code == 200


def test_timestamps_are_timezone_aware(client):
    sid = new_session(client)
    started = client.get(f"/api/sessions/{sid}").json()["started_at"]
    assert started.endswith(("Z", "+00:00"))

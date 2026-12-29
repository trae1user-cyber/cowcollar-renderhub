"""Storage: MongoDB Atlas when MONGODB_URI is set, memory otherwise.

Collections
-----------
decisions : one document per 13 s window decision.
daily     : one document per cow per day (counts per behaviour and posture).
alerts    : heat / illness / collar-offline alerts, opened and closed.
devices   : phone push tokens registered by the Android app.
models    : GridFS bucket with the uploaded model files.

The memory fallback keeps the service running for a local test. Data is lost
when the process stops.
"""

from __future__ import annotations

import datetime as dt
import uuid
from io import BytesIO
from typing import Any

from . import settings


def utcnow() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def iso(moment: dt.datetime | None = None) -> str:
    return (moment or utcnow()).isoformat(timespec="seconds")


class Store:
    def __init__(self, uri: str, db_name: str) -> None:
        self.uri = uri.strip()
        self.db_name = db_name
        self.mode = "memory"
        self.error = ""
        self.client = None
        self.db = None
        self.bucket = None
        self._decisions: list[dict] = []
        self._daily: dict[str, dict] = {}
        self._alerts: list[dict] = []
        self._devices: dict[str, dict] = {}
        self._models: dict[str, bytes] = {}

        if self.uri:
            try:
                from gridfs import GridFSBucket
                from pymongo import MongoClient

                client = MongoClient(self.uri, serverSelectionTimeoutMS=5000,
                                     connectTimeoutMS=5000, socketTimeoutMS=15000)
                client.admin.command("ping")
                self.client = client
                self.db = client[self.db_name]
                self.bucket = GridFSBucket(self.db, bucket_name="models")
                self.db.decisions.create_index([("cow_id", 1), ("at", -1)])
                self.db.alerts.create_index([("cow_id", 1), ("status", 1), ("type", 1)])
                self.db.devices.create_index([("token", 1)], unique=True)
                self.db.devices.create_index([("cow_id", 1)])
                self.mode = "mongodb"
            except Exception as exc:  # noqa: BLE001
                self.error = f"{type(exc).__name__}: {exc}"
                print(f"[store] MongoDB not available, using memory: {self.error}", flush=True)
                self.client = None
                self.db = None
                self.bucket = None
        else:
            print("[store] MONGODB_URI is empty, using memory storage.", flush=True)

    # -- decisions ----------------------------------------------------------
    def save_decision(self, doc: dict) -> None:
        doc = dict(doc)
        if self.db is not None:
            self.db.decisions.insert_one(doc)
            day = doc["at"][:10]
            key = f"{doc['cow_id']}|{day}"
            inc = {"total": 1,
                   f"labels.{doc['behavior']}": 1,
                   f"posture.{doc['posture']}": 1}
            self.db.daily.update_one(
                {"_id": key},
                {"$setOnInsert": {"cow_id": doc["cow_id"], "date": day},
                 "$inc": inc},
                upsert=True)
            return
        self._decisions.append(doc)
        key = f"{doc['cow_id']}|{doc['at'][:10]}"
        row = self._daily.setdefault(key, {
            "cow_id": doc["cow_id"], "date": doc["at"][:10], "total": 0,
            "labels": {}, "posture": {}})
        row["total"] += 1
        row["labels"][doc["behavior"]] = row["labels"].get(doc["behavior"], 0) + 1
        row["posture"][doc["posture"]] = row["posture"].get(doc["posture"], 0) + 1

    def last_decision(self, cow_id: str) -> dict | None:
        if self.db is not None:
            return self.db.decisions.find_one(
                {"cow_id": cow_id}, {"_id": 0}, sort=[("at", -1)])
        rows = [d for d in self._decisions if d["cow_id"] == cow_id]
        return dict(rows[-1]) if rows else None

    def decisions(self, cow_id: str, since: str | None = None, limit: int = 100) -> list[dict]:
        limit = max(1, min(int(limit), 1000))
        if self.db is not None:
            query: dict[str, Any] = {"cow_id": cow_id}
            if since:
                query["at"] = {"$gte": since}
            cursor = self.db.decisions.find(query, {"_id": 0}).sort("at", -1).limit(limit)
            return list(cursor)
        rows = [d for d in self._decisions
                if d["cow_id"] == cow_id and (not since or d["at"] >= since)]
        return [dict(d) for d in reversed(rows[-limit:])]

    def decision_count(self, cow_id: str) -> int:
        if self.db is not None:
            return int(self.db.decisions.count_documents({"cow_id": cow_id}))
        return sum(1 for d in self._decisions if d["cow_id"] == cow_id)

    def hourly(self, cow_id: str, since: str, until: str) -> list[dict]:
        """Counts per UTC hour, between two ISO timestamps."""
        if self.db is not None:
            group: dict[str, Any] = {
                "_id": {"$substrCP": ["$at", 0, 13]},
                "n": {"$sum": 1},
            }
            for label in settings.BEHAVIORS:
                group[label] = {"$sum": {"$cond": [{"$eq": ["$behavior", label]}, 1, 0]}}
            group["ruminating_lying"] = {"$sum": {"$cond": [{"$and": [
                {"$eq": ["$behavior", "RUMINATING"]}, {"$eq": ["$posture", "LYING"]}]}, 1, 0]}}
            group["ruminating_standing"] = {"$sum": {"$cond": [{"$and": [
                {"$eq": ["$behavior", "RUMINATING"]}, {"$eq": ["$posture", "STANDING"]}]}, 1, 0]}}
            pipeline = [
                {"$match": {"cow_id": cow_id, "at": {"$gte": since, "$lte": until}}},
                {"$group": group},
                {"$sort": {"_id": 1}},
            ]
            rows = list(self.db.decisions.aggregate(pipeline))
            return [{"hour": row.pop("_id"), **row} for row in rows]

        buckets: dict[str, dict] = {}
        for d in self._decisions:
            if d["cow_id"] != cow_id or d["at"] < since or d["at"] > until:
                continue
            hour = d["at"][:13]
            row = buckets.setdefault(hour, {"hour": hour, "n": 0,
                                            **{label: 0 for label in settings.BEHAVIORS},
                                            "ruminating_lying": 0, "ruminating_standing": 0})
            row["n"] += 1
            row[d["behavior"]] = row.get(d["behavior"], 0) + 1
            if d["behavior"] == "RUMINATING" and d["posture"] == "LYING":
                row["ruminating_lying"] += 1
            if d["behavior"] == "RUMINATING" and d["posture"] == "STANDING":
                row["ruminating_standing"] += 1
        return [buckets[key] for key in sorted(buckets)]

    def daily_rows(self, cow_id: str, since_date: str, before_date: str) -> list[dict]:
        """Daily summaries with since_date <= date < before_date, oldest first."""
        if self.db is not None:
            cursor = self.db.daily.find(
                {"cow_id": cow_id, "date": {"$gte": since_date, "$lt": before_date}},
                {"_id": 0}).sort("date", 1)
            return list(cursor)
        rows = [dict(v) for k, v in self._daily.items()
                if v["cow_id"] == cow_id and since_date <= v["date"] < before_date]
        return sorted(rows, key=lambda row: row["date"])

    def daily_for(self, cow_id: str, date: str) -> dict | None:
        if self.db is not None:
            return self.db.daily.find_one({"_id": f"{cow_id}|{date}"}, {"_id": 0})
        row = self._daily.get(f"{cow_id}|{date}")
        return dict(row) if row else None

    # -- alerts -------------------------------------------------------------
    def is_open(self, cow_id: str, kind: str) -> bool:
        if self.db is not None:
            return self.db.alerts.find_one(
                {"cow_id": cow_id, "type": kind, "status": "open"}) is not None
        return any(a["cow_id"] == cow_id and a["type"] == kind and a["status"] == "open"
                   for a in self._alerts)

    def open_alert(self, cow_id: str, kind: str, severity: str,
                   message: str, at: str) -> str:
        doc = {"cow_id": cow_id, "type": kind, "severity": severity,
               "message": message, "status": "open", "opened_at": at,
               "closed_at": None}
        if self.db is not None:
            result = self.db.alerts.insert_one(dict(doc))
            return str(result.inserted_id)
        doc["id"] = uuid.uuid4().hex[:12]
        self._alerts.append(doc)
        return doc["id"]

    def close_alert(self, cow_id: str, kind: str, at: str) -> None:
        if self.db is not None:
            self.db.alerts.update_many(
                {"cow_id": cow_id, "type": kind, "status": "open"},
                {"$set": {"status": "closed", "closed_at": at}})
            return
        for alert in self._alerts:
            if alert["cow_id"] == cow_id and alert["type"] == kind and alert["status"] == "open":
                alert["status"] = "closed"
                alert["closed_at"] = at

    def last_alert_at(self, cow_id: str, kind: str) -> str | None:
        if self.db is not None:
            row = self.db.alerts.find_one(
                {"cow_id": cow_id, "type": kind}, {"_id": 0},
                sort=[("opened_at", -1)])
            return row["opened_at"] if row else None
        rows = [a for a in self._alerts if a["cow_id"] == cow_id and a["type"] == kind]
        return rows[-1]["opened_at"] if rows else None

    def alerts(self, cow_id: str, limit: int = 20) -> list[dict]:
        limit = max(1, min(int(limit), 100))
        if self.db is not None:
            cursor = self.db.alerts.find({"cow_id": cow_id}, {"_id": 0}) \
                .sort("opened_at", -1).limit(limit)
            return list(cursor)
        rows = [dict(a) for a in self._alerts if a["cow_id"] == cow_id]
        return list(reversed(rows[-limit:]))

    # -- phone push devices -------------------------------------------------
    def register_device(self, token: str, platform: str = "android", cow_id: str = "",
                        device_id: str = "", app_version: str = "") -> None:
        """Save or update one phone push token."""
        doc = {"token": token, "platform": platform or "android",
               "cow_id": cow_id, "device_id": device_id,
               "app_version": app_version, "updated_at": iso()}
        if self.db is not None:
            self.db.devices.update_one({"token": token}, {"$set": doc}, upsert=True)
            return
        self._devices[token] = doc

    def remove_device_token(self, token: str) -> bool:
        if self.db is not None:
            return self.db.devices.delete_one({"token": token}).deleted_count > 0
        return self._devices.pop(token, None) is not None

    def device_tokens(self, cow_id: str | None = None) -> list[str]:
        """Push tokens for one cow. A token saved without a cow gets every cow."""
        if self.db is not None:
            query: dict[str, Any] = {}
            if cow_id:
                query = {"$or": [{"cow_id": cow_id}, {"cow_id": {"$in": ["", None]}}]}
            return [row["token"] for row in self.db.devices.find(query, {"token": 1})]
        return [doc["token"] for doc in self._devices.values()
                if not cow_id or not doc.get("cow_id") or doc.get("cow_id") == cow_id]

    def device_count(self, cow_id: str | None = None) -> int:
        if self.db is not None:
            query: dict[str, Any] = {}
            if cow_id:
                query = {"$or": [{"cow_id": cow_id}, {"cow_id": {"$in": ["", None]}}]}
            return int(self.db.devices.count_documents(query))
        return len(self.device_tokens(cow_id))

    # -- model files --------------------------------------------------------
    def put_model(self, name: str, data: bytes) -> None:
        if self.bucket is not None:
            for old in self.bucket.find({"filename": name}):
                self.bucket.delete(old._id)
            self.bucket.upload_from_stream(name, BytesIO(data))
            return
        self._models[name] = data

    def get_model(self, name: str) -> bytes | None:
        if self.bucket is not None:
            for old in self.bucket.find({"filename": name}).sort("uploadDate", -1).limit(1):
                stream = self.bucket.open_download_stream(old._id)
                return stream.read()
            return None
        return self._models.get(name)

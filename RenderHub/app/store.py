"""Storage: MongoDB Atlas when MONGODB_URI is set, memory otherwise.

Collections
-----------
decisions : one document per 13 s window decision. Raw rows. A TTL index removes
            them after DATA_RETENTION_DAYS (default 180).
daily     : one document per cow per LOCAL day (counts per behaviour and posture).
blocks    : one document per cow, LOCAL day and 3-hour block (0..7).
alerts    : heat / illness / collar-offline alerts, opened and closed.
devices   : collar health: one document per collar (battery, Wi-Fi, status,
            last_seen, firmware).
cows      : cow profiles (name, breed, age, device_id).
push_tokens : phone push tokens registered by the Android app.
models    : GridFS bucket with the uploaded model files.
_meta     : schema version for the summary migration.

daily and blocks are small, derived from decisions, and stay forever. If the
schema version is old, `ensure_summary_schema` rebuilds both from decisions.

The memory fallback keeps the service running for a local test. Data is lost
when the process stops.
"""

from __future__ import annotations

import datetime as dt
import uuid
from io import BytesIO
from typing import Any

from pymongo import InsertOne, UpdateOne
from pymongo.errors import PyMongoError

from . import settings, timekeys as tk

SUMMARY_SCHEMA_VERSION = 2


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
        self._blocks: dict[str, dict] = {}
        self._alerts: list[dict] = []
        self._devices: dict[str, dict] = {}
        self._collar_devices: dict[str, dict] = {}
        self._cows: dict[str, dict] = {}
        self._models: dict[str, bytes] = {}

        if self.uri:
            try:
                from gridfs import GridFSBucket
                from pymongo import MongoClient

                client = MongoClient(self.uri, serverSelectionTimeoutMS=5000,
                                     connectTimeoutMS=5000, socketTimeoutMS=15000,
                                     maxPoolSize=20, retryWrites=True,
                                     appname="CowCollarRenderHub")
                client.admin.command("ping")
                self.client = client
                self.db = client[self.db_name]
                self.bucket = GridFSBucket(self.db, bucket_name="models")
                self._ensure_indexes()
                self.mode = "mongodb"
            except Exception as exc:  # noqa: BLE001
                self.error = f"{type(exc).__name__}: {exc}"
                print(f"[store] MongoDB not available, using memory: {self.error}", flush=True)
                self.client = None
                self.db = None
                self.bucket = None
        else:
            print("[store] MONGODB_URI is empty, using memory storage.", flush=True)

    def _ensure_indexes(self) -> None:
        assert self.db is not None
        self.db.decisions.create_index([("cow_id", 1), ("at", -1)])
        self.db.decisions.create_index([("cow_id", 1), ("local_day", 1)])
        self.db.decisions.create_index([("cow_id", 1), ("behavior", 1)])
        if settings.DATA_RETENTION_DAYS > 0:
            self.db.decisions.create_index([("expire_at", 1)], expireAfterSeconds=0)
        self.db.daily.create_index([("cow_id", 1), ("date", 1)])
        self.db.blocks.create_index([("cow_id", 1), ("date", 1), ("block", 1)])
        self.db.alerts.create_index([("cow_id", 1), ("status", 1), ("type", 1)])
        self.db.alerts.create_index([("cow_id", 1), ("opened_at", -1)])
        if settings.ALERT_RETENTION_DAYS > 0:
            self.db.alerts.create_index([("expire_at", 1)], expireAfterSeconds=0)
        self.db.push_tokens.create_index([("token", 1)], unique=True)
        self.db.push_tokens.create_index([("cow_id", 1)])
        if settings.DEVICE_RETENTION_DAYS > 0:
            self.db.push_tokens.create_index([("expire_at", 1)], expireAfterSeconds=0)
        self.db.devices.create_index([("device_id", 1)], unique=True)
        self.db.devices.create_index([("cow_id", 1)])
        self.db.cows.create_index([("cow_id", 1)], unique=True)

    # -- derived summaries ---------------------------------------------------
    @staticmethod
    def _inc_fields(doc: dict) -> dict:
        return {"total": 1,
                f"labels.{doc['behavior']}": 1,
                f"posture.{doc['posture']}": 1}

    def _bump_memory(self, table: dict[str, dict], key: str, doc: dict,
                     day: str, block: int | None = None) -> None:
        row = table.get(key)
        if row is None:
            row = {"cow_id": doc["cow_id"], "date": day, "total": 0,
                   "labels": {}, "posture": {}}
            if block is not None:
                row["block"] = block
            table[key] = row
        row["total"] += 1
        row["labels"][doc["behavior"]] = row["labels"].get(doc["behavior"], 0) + 1
        row["posture"][doc["posture"]] = row["posture"].get(doc["posture"], 0) + 1

    # -- decisions ----------------------------------------------------------
    def save_decision(self, doc: dict) -> None:
        doc = dict(doc)
        moment = tk.parse_iso(doc.get("at")) or tk.utcnow()
        day = tk.local_day(moment)
        block = tk.block_index(moment)
        doc.setdefault("local_day", day)
        doc.setdefault("local_block", block)
        now = tk.utcnow()
        doc.setdefault("created_at", now)
        if settings.DATA_RETENTION_DAYS > 0:
            doc["expire_at"] = now + dt.timedelta(days=settings.DATA_RETENTION_DAYS)

        if self.db is not None:
            inc = self._inc_fields(doc)
            # One round trip: save the decision and bump the daily and 3-hour
            # summaries together.
            self.db.decisions.bulk_write([
                InsertOne(doc),
                UpdateOne(
                    {"_id": f"{doc['cow_id']}|{day}"},
                    {"$setOnInsert": {"cow_id": doc["cow_id"], "date": day},
                     "$inc": inc},
                    upsert=True),
                UpdateOne(
                    {"_id": f"{doc['cow_id']}|{day}|{block}"},
                    {"$setOnInsert": {"cow_id": doc["cow_id"], "date": day,
                                      "block": block},
                     "$inc": inc},
                    upsert=True),
            ], ordered=False)
            return

        self._decisions.append(doc)
        self._bump_memory(self._daily, f"{doc['cow_id']}|{day}", doc, day)
        self._bump_memory(self._blocks, f"{doc['cow_id']}|{day}|{block}", doc,
                          day, block)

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

    def has_decisions_at_least(self, cow_id: str, count: int) -> bool:
        """Cheap check for alerts: stop reading as soon as `count` rows exist."""
        count = max(1, int(count))
        if self.db is not None:
            rows = self.db.decisions.find({"cow_id": cow_id}, {"_id": 1}).limit(count)
            return len(list(rows)) >= count
        return sum(1 for d in self._decisions if d["cow_id"] == cow_id) >= count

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

    def blocks_rows(self, cow_id: str, since_date: str, before_date: str) -> list[dict]:
        """3-hour block summaries with since_date <= date < before_date."""
        if self.db is not None:
            cursor = self.db.blocks.find(
                {"cow_id": cow_id, "date": {"$gte": since_date, "$lt": before_date}},
                {"_id": 0}).sort([("date", 1), ("block", 1)])
            return list(cursor)
        rows = [dict(v) for v in self._blocks.values()
                if v["cow_id"] == cow_id and since_date <= v["date"] < before_date]
        return sorted(rows, key=lambda row: (row["date"], int(row.get("block") or 0)))

    # -- schema migration ----------------------------------------------------
    def ensure_summary_schema(self) -> bool:
        """Rebuild daily + blocks from decisions once, using the local day key.

        Safe to call on every start. Does nothing when the schema is current.
        """
        if self.db is None:
            return False
        try:
            meta = self.db["_meta"].find_one({"_id": "summary_schema"})
            if meta and int(meta.get("version") or 0) >= SUMMARY_SCHEMA_VERSION:
                return False
            cows = [c for c in self.db.decisions.distinct("cow_id") if c]
            for cow in cows:
                self.rebuild_summaries(cow)
            self.db["_meta"].update_one(
                {"_id": "summary_schema"},
                {"$set": {"version": SUMMARY_SCHEMA_VERSION, "completed_at": tk.utcnow(),
                          "local_offset_minutes": tk.offset_minutes()}},
                upsert=True)
            print(f"[store] rebuilt summaries for {len(cows)} cow(s)", flush=True)
            return True
        except Exception as exc:  # noqa: BLE001 - keep the service serving
            print(f"[store] summary migration skipped: {type(exc).__name__}: {exc}",
                  flush=True)
            return False

    def rebuild_summaries(self, cow_id: str) -> None:
        """Delete derived daily/blocks for one cow and rebuild from decisions."""
        if self.db is None:
            return
        # Backfill summary keys on old raw rows (pipeline update, Atlas 4.2+).
        offset_ms = tk.offset_minutes() * 60 * 1000
        retention_ms = settings.DATA_RETENTION_DAYS * 24 * 3600 * 1000
        try:
            self.db.decisions.update_many(
                {"cow_id": cow_id, "local_day": {"$exists": False},
                 "at": {"$type": "string"}},
                [
                    {"$set": {"_local_dt": {"$add": [
                        {"$dateFromString": {"dateString": "$at"}}, offset_ms]}}},
                    {"$set": {
                        "local_day": {"$dateToString": {"format": "%Y-%m-%d",
                                                        "date": "$_local_dt"}},
                        "local_block": {"$toInt": {"$floor": {"$divide": [
                            {"$hour": "$_local_dt"}, 3]}}},
                        "created_at": {"$toDate": "$at"},
                        "expire_at": {"$add": [{"$toDate": "$at"}, retention_ms]},
                    }},
                    {"$unset": "_local_dt"},
                ])
        except PyMongoError as exc:
            print(f"[store] could not tag old decisions: {exc}", flush=True)

        group: dict[str, Any] = {
            "_id": {"day": "$local_day", "block": "$local_block"},
            "total": {"$sum": 1},
        }
        for label in settings.BEHAVIORS:
            group[label] = {"$sum": {"$cond": [{"$eq": ["$behavior", label]}, 1, 0]}}
        for posture in settings.POSTURES:
            group[posture] = {"$sum": {"$cond": [{"$eq": ["$posture", posture]}, 1, 0]}}
        rows = list(self.db.decisions.aggregate([
            {"$match": {"cow_id": cow_id, "local_day": {"$exists": True}}},
            {"$group": group},
        ]))
        self.db.daily.delete_many({"cow_id": cow_id})
        self.db.blocks.delete_many({"cow_id": cow_id})

        daily_ops: list[UpdateOne] = []
        block_ops: list[UpdateOne] = []
        for row in rows:
            key = row.get("_id") or {}
            day = key.get("day")
            block = int(key.get("block") or 0)
            total = int(row.get("total") or 0)
            if not day or total <= 0:
                continue
            labels = {label: int(row.get(label) or 0) for label in settings.BEHAVIORS}
            postures = {posture: int(row.get(posture) or 0) for posture in settings.POSTURES}
            doc = {"cow_id": cow_id, "date": day, "total": total,
                   "labels": labels, "posture": postures}
            daily_ops.append(UpdateOne(
                {"_id": f"{cow_id}|{day}"}, {"$set": doc}, upsert=True))
            block_doc = dict(doc, block=block)
            block_ops.append(UpdateOne(
                {"_id": f"{cow_id}|{day}|{block}"},
                {"$set": block_doc}, upsert=True))
        if daily_ops:
            self.db.daily.bulk_write(daily_ops, ordered=False)
        if block_ops:
            self.db.blocks.bulk_write(block_ops, ordered=False)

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
        if settings.ALERT_RETENTION_DAYS > 0:
            doc["expire_at"] = tk.utcnow() + dt.timedelta(days=settings.ALERT_RETENTION_DAYS)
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
            cursor = self.db.alerts.find({"cow_id": cow_id}) \
                .sort("opened_at", -1).limit(limit)
            rows = []
            for row in cursor:
                row["id"] = str(row.pop("_id"))
                rows.append(row)
            return rows
        rows = [dict(a) for a in self._alerts if a["cow_id"] == cow_id]
        return list(reversed(rows[-limit:]))

    # -- phone push devices -------------------------------------------------
    def register_device(self, token: str, platform: str = "android", cow_id: str = "",
                        device_id: str = "", app_version: str = "") -> None:
        """Save or update one phone push token."""
        now = tk.utcnow()
        doc = {"token": token, "platform": platform or "android",
               "cow_id": cow_id, "device_id": device_id,
               "app_version": app_version, "updated_at": iso(now),
               "updated_dt": now}
        if settings.DEVICE_RETENTION_DAYS > 0:
            doc["expire_at"] = now + dt.timedelta(days=settings.DEVICE_RETENTION_DAYS)
        if self.db is not None:
            self.db.push_tokens.update_one({"token": token}, {"$set": doc}, upsert=True)
            return
        self._devices[token] = doc

    def remove_device_token(self, token: str) -> bool:
        if self.db is not None:
            return self.db.push_tokens.delete_one({"token": token}).deleted_count > 0
        return self._devices.pop(token, None) is not None

    def device_tokens(self, cow_id: str | None = None) -> list[str]:
        """Push tokens for one cow. A token saved without a cow gets every cow."""
        if self.db is not None:
            query: dict[str, Any] = {}
            if cow_id:
                query = {"$or": [{"cow_id": cow_id}, {"cow_id": {"$in": ["", None]}}]}
            return [row["token"] for row in self.db.push_tokens.find(query, {"token": 1})]
        return [doc["token"] for doc in self._devices.values()
                if not cow_id or not doc.get("cow_id") or doc.get("cow_id") == cow_id]

    def device_count(self, cow_id: str | None = None) -> int:
        if self.db is not None:
            query: dict[str, Any] = {}
            if cow_id:
                query = {"$or": [{"cow_id": cow_id}, {"cow_id": {"$in": ["", None]}}]}
            return int(self.db.push_tokens.count_documents(query))
        return len(self.device_tokens(cow_id))

    # -- collar devices and cow profiles -------------------------------------
    def ensure_cow(self, cow_id: str, device_id: str = "", name: str | None = None) -> None:
        """Create the cow profile once; later samples do not overwrite it."""
        doc = {"cow_id": cow_id, "name": name or cow_id,
               "breed": "", "age": None, "device_id": device_id}
        if self.db is not None:
            self.db.cows.update_one({"cow_id": cow_id},
                                    {"$setOnInsert": doc}, upsert=True)
            return
        self._cows.setdefault(cow_id, doc)

    def cow(self, cow_id: str) -> dict | None:
        if self.db is not None:
            return self.db.cows.find_one({"cow_id": cow_id}, {"_id": 0})
        row = self._cows.get(cow_id)
        return dict(row) if row else None

    def upsert_collar_device(self, device_id: str, cow_id: str, battery: int | None,
                             battery_mv: int | None, wifi_signal: int | None,
                             status: str, last_seen: str,
                             firmware: str | None = None) -> None:
        """Latest health of one collar, one document per device_id."""
        doc = {"device_id": device_id, "cow_id": cow_id,
               "battery": battery, "battery_mv": battery_mv,
               "wifi_signal": wifi_signal, "status": status,
               "last_seen": last_seen, "updated_at": iso()}
        if firmware:
            doc["firmware"] = firmware
        if self.db is not None:
            self.db.devices.update_one({"device_id": device_id},
                                       {"$set": doc}, upsert=True)
            return
        self._collar_devices[device_id] = doc

    def collar_device(self, device_id: str) -> dict | None:
        if self.db is not None:
            return self.db.devices.find_one({"device_id": device_id}, {"_id": 0})
        row = self._collar_devices.get(device_id)
        return dict(row) if row else None

    def collar_devices(self, cow_id: str | None = None) -> list[dict]:
        if self.db is not None:
            query: dict[str, Any] = {"cow_id": cow_id} if cow_id else {}
            return list(self.db.devices.find(query, {"_id": 0}))
        rows = [dict(doc) for doc in self._collar_devices.values()
                if not cow_id or doc.get("cow_id") == cow_id]
        return rows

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

    # -- data management ----------------------------------------------------
    def stats(self) -> dict:
        """Counts shown on the Device tab and /api/health."""
        out: dict[str, Any] = {
            "mode": self.mode,
            "decisions": 0, "daily": 0, "blocks": 0, "alerts": 0,
            "devices": 0, "collars": 0, "cows": 0, "models": len(self._models),
            "retention_days": settings.DATA_RETENTION_DAYS,
            "local_offset_minutes": tk.offset_minutes(),
        }
        if self.db is not None:
            try:
                # decisions is the big collection: metadata estimate is O(1)
                # instead of a full count scan on every /api/health.
                out["decisions"] = int(self.db.decisions.estimated_document_count())
                out["daily"] = int(self.db.daily.count_documents({}))
                out["blocks"] = int(self.db.blocks.count_documents({}))
                out["alerts"] = int(self.db.alerts.count_documents({}))
                out["devices"] = int(self.db.push_tokens.count_documents({}))
                out["collars"] = int(self.db.devices.count_documents({}))
                out["cows"] = int(self.db.cows.count_documents({}))
                out["models"] = int(self.db["models.files"].count_documents({}))
            except Exception as exc:  # noqa: BLE001
                out["error"] = f"{type(exc).__name__}: {exc}"
            return out
        out["decisions"] = len(self._decisions)
        out["daily"] = len(self._daily)
        out["blocks"] = len(self._blocks)
        out["alerts"] = len(self._alerts)
        out["devices"] = len(self._devices)
        out["collars"] = len(self._collar_devices)
        out["cows"] = len(self._cows)
        return out

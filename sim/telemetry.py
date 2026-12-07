"""Solar Sponge - controller <-> platform message formats.

This is the reference encoding the realtime stream uses. It is compact enough for LoRaWAN
(IN865 band, payload limit 51 bytes at the slowest data rates) and works unchanged over
4G / NB-IoT with MQTT, where the same bytes travel as the MQTT payload.

Uplink   0x11 TELEMETRY  every 15 min and on every relay change          24 bytes
Uplink   0x12 HEARTBEAT  every 6 h when nothing else was sent           12 bytes
Uplink   0x13 ACK        after a schedule is stored                      14 bytes
Downlink 0x21 SCHEDULE   once a day (D-1 ~19:00), signed                 35 bytes

Integrity: every frame carries a per-device HMAC-SHA256 tag (truncated), on top of LoRaWAN's
own AES-128 network and application session keys, so a schedule is accepted only if it came
from the platform and has a newer sequence number than the last one (replay protection).
A production build would use a secure element per box; the HMAC here shows the mechanism.
"""
import hashlib
import hmac
import math
import struct

MASTER_KEY = b"solar-sponge-demo-master-key"     # demo only; real keys live in an HSM / secure element

T_TELEMETRY, T_HEARTBEAT, T_ACK, T_SCHEDULE = 0x11, 0x12, 0x13, 0x21
FLAG_BITS = ["relay_on", "schedule_active", "owner_override", "tank_full", "tank_low",
             "low_voltage_hold", "offline_mode", "event_day"]
DEVICE_TYPES = {1: "pump", 2: "erick_charger", 3: "inverter"}


def device_key(device_id):
    return hmac.new(MASTER_KEY, struct.pack(">I", device_id), hashlib.sha256).digest()[:16]


def _tag(device_id, body, n):
    return hmac.new(device_key(device_id), body, hashlib.sha256).digest()[:n]


def pack_flags(**kw):
    return sum(1 << i for i, b in enumerate(FLAG_BITS) if kw.get(b))


def unpack_flags(v):
    return {b: bool(v >> i & 1) for i, b in enumerate(FLAG_BITS)}


def encode_telemetry(device_id, ts, flags, power_w, energy_wh, voltage_v, fcnt):
    body = struct.pack(">BIIBHIHH", T_TELEMETRY, device_id, int(ts), flags,
                       int(max(0, min(power_w, 65535))), int(energy_wh) & 0xFFFFFFFF,
                       int(round(voltage_v * 10)), fcnt & 0xFFFF)
    return body + _tag(device_id, body, 4)


def decode_telemetry(frame):
    body, tag = frame[:-4], frame[-4:]
    t, dev, ts, flags, p, e, v, fcnt = struct.unpack(">BIIBHIHH", body)
    assert t == T_TELEMETRY
    ok = hmac.compare_digest(tag, _tag(dev, body, 4))
    return dict(type="TELEMETRY", device_id=dev, ts=ts, power_w=p, energy_wh=e, voltage_v=v / 10,
                fcnt=fcnt, mac_ok=ok, **unpack_flags(flags))


def encode_schedule(device_id, day_index, slot_bits, event, win_start, win_end, max_kw, stagger_s, seq):
    """slot_bits: 96 booleans, True = appliance allowed to run in that 15-min slot."""
    bitmap = 0
    for i, b in enumerate(slot_bits):
        if b:
            bitmap |= 1 << (95 - i)
    body = (struct.pack(">BIH", T_SCHEDULE, device_id, day_index) + bitmap.to_bytes(12, "big")
            + struct.pack(">BBBBHH", int(event), win_start, win_end, int(round(max_kw * 10)), stagger_s, seq))
    return body + _tag(device_id, body, 8)


def decode_schedule(frame):
    body, tag = frame[:-8], frame[-8:]
    t, dev, day = struct.unpack(">BIH", body[:7])
    bitmap = int.from_bytes(body[7:19], "big")
    event, ws, we, mk, stagger, seq = struct.unpack(">BBBBHH", body[19:])
    slots = [bool(bitmap >> (95 - i) & 1) for i in range(96)]
    return dict(type="SCHEDULE", device_id=dev, day_index=day, slots=slots, event=bool(event),
                window=(ws, we), max_kw=mk / 10, stagger_s=stagger, seq=seq,
                mac_ok=hmac.compare_digest(tag, _tag(dev, body, 8)))


def encode_ack(device_id, seq, status, ts):
    body = struct.pack(">BIHBI", T_ACK, device_id, seq, status, int(ts))
    return body + _tag(device_id, body, 2)


def encode_heartbeat(device_id, ts, battery_or_fw):
    body = struct.pack(">BIIB", T_HEARTBEAT, device_id, int(ts), battery_or_fw)
    return body + _tag(device_id, body, 2)


def lora_airtime_ms(payload_bytes, sf=9, bw_khz=125, cr=1, preamble=8, header=True, crc=True):
    """Semtech AN1200.13 time-on-air. LoRaWAN adds 13 bytes of MAC overhead to the app payload."""
    pl = payload_bytes + 13
    t_sym = (2 ** sf) / (bw_khz * 1000) * 1000
    de = 1 if (sf >= 11 and bw_khz == 125) else 0
    n = 8 + max(math.ceil((8 * pl - 4 * sf + 28 + 16 * crc - 20 * (not header)) / (4 * (sf - 2 * de)))
                * (cr + 4), 0)
    return (preamble + 4.25) * t_sym + n * t_sym


def link_budget_table():
    rows = []
    for name, n in [("TELEMETRY", 24), ("HEARTBEAT", 12), ("ACK", 14), ("SCHEDULE", 35)]:
        rows.append(dict(message=name, bytes=n, **{f"SF{sf}_ms": round(lora_airtime_ms(n, sf), 1)
                                                    for sf in (7, 9, 12)}))
    return rows

"""Canonical connection-record schema shared by every adapter (the column allow-list) and its strict contract."""

from typing import Literal

import polars as pl
from pydantic import Field, TypeAdapter

from trilens.utils.config import StrictModel

# Allow-list: adapters emit exactly these columns; anything else in a source file is dropped on read.
# label/family exist only for labelled sources and are never model inputs.
CANONICAL: dict[str, type[pl.DataType] | pl.DataType] = {
    "ts": pl.Float64,
    "uid": pl.String,
    "orig_h": pl.String,
    "orig_p": pl.Int32,
    "resp_h": pl.String,
    "resp_p": pl.Int32,
    "proto": pl.String,
    "service": pl.String,
    "duration": pl.Float64,
    "orig_bytes": pl.Int64,
    "resp_bytes": pl.Int64,
    "conn_state": pl.String,
    "local_orig": pl.Boolean,
    "local_resp": pl.Boolean,
    "missed_bytes": pl.Int64,
    "orig_pkts": pl.Int64,
    "orig_ip_bytes": pl.Int64,
    "resp_pkts": pl.Int64,
    "resp_ip_bytes": pl.Int64,
    "has_dns": pl.Boolean,
    "dns_query": pl.String,
    "dns_qtype": pl.Int32,
    "dns_rcode": pl.Int32,
    "dns_AA": pl.Boolean,
    "dns_RD": pl.Boolean,
    "dns_RA": pl.Boolean,
    "dns_rejected": pl.Boolean,
    "has_ssl": pl.Boolean,
    "ssl_version": pl.String,
    "ssl_resumed": pl.Boolean,
    "ssl_established": pl.Boolean,
    "ssl_subject": pl.String,
    "ssl_server_name": pl.String,
    "has_http": pl.Boolean,
    "http_method": pl.String,
    "http_host": pl.String,
    "http_uri": pl.String,
    "http_user_agent": pl.String,
    "http_status_code": pl.Int32,
    "http_request_body_len": pl.Int64,
    "http_response_body_len": pl.Int64,
    "has_weird": pl.Boolean,
    "weird_name": pl.String,
    "weird_notice": pl.Boolean,
    "label": pl.Int8,
    "family": pl.String,
}

CONN_STATES = ("S0", "S1", "SF", "REJ", "S2", "S3", "RSTO", "RSTR", "RSTOS0", "RSTRH", "SH", "SHR", "OTH")
STRING_FIELDS = {
    "dns_query": "dns",
    "http_uri": "uri",
    "http_user_agent": "ua",
    "ssl_subject": "tls",
    "weird_name": "weird",
}

_U16 = Field(ge=0, le=65535)
_NN = Field(default=None, ge=0)


class ConnRecord(StrictModel):
    """One Zeek connection with its first DNS/HTTP/SSL/weird companion record, after the parse layer."""

    ts: float = Field(gt=0)
    uid: str | None = None
    orig_h: str = Field(min_length=2, max_length=45)
    orig_p: int = _U16
    resp_h: str = Field(min_length=2, max_length=45)
    resp_p: int = _U16
    proto: Literal["tcp", "udp", "icmp", "unknown_transport"]
    service: str | None = Field(default=None, max_length=64)
    duration: float | None = _NN
    orig_bytes: int | None = _NN
    resp_bytes: int | None = _NN
    conn_state: Literal[CONN_STATES] | None = None  # type: ignore[valid-type]
    local_orig: bool | None = None
    local_resp: bool | None = None
    missed_bytes: int | None = _NN
    orig_pkts: int | None = _NN
    orig_ip_bytes: int | None = _NN
    resp_pkts: int | None = _NN
    resp_ip_bytes: int | None = _NN
    has_dns: bool
    dns_query: str | None = Field(default=None, max_length=1024)
    dns_qtype: int | None = Field(default=None, ge=0, le=65535)
    dns_rcode: int | None = Field(default=None, ge=0, le=65535)
    dns_AA: bool | None = None
    dns_RD: bool | None = None
    dns_RA: bool | None = None
    dns_rejected: bool | None = None
    has_ssl: bool
    ssl_version: str | None = Field(default=None, max_length=32)
    ssl_resumed: bool | None = None
    ssl_established: bool | None = None
    ssl_subject: str | None = Field(default=None, max_length=2048)
    ssl_server_name: str | None = Field(default=None, max_length=1024)
    has_http: bool
    http_method: str | None = Field(default=None, max_length=32)
    http_host: str | None = Field(default=None, max_length=1024)
    http_uri: str | None = Field(default=None, max_length=8192)
    http_user_agent: str | None = Field(default=None, max_length=2048)
    http_status_code: int | None = Field(default=None, ge=0, le=999)
    http_request_body_len: int | None = _NN
    http_response_body_len: int | None = _NN
    has_weird: bool
    weird_name: str | None = Field(default=None, max_length=256)
    weird_notice: bool | None = None
    label: Literal[0, 1] | None = None
    family: str | None = None


RECORDS = TypeAdapter(list[ConnRecord])


def empty_canonical() -> pl.DataFrame:
    """Return an empty frame with the canonical schema."""
    return pl.DataFrame(schema=CANONICAL)
